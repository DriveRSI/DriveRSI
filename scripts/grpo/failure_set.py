from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import re
import shutil
from pathlib import Path

import numpy as np

from src.navsim.grpo import GRPO_UPDATES

PROBE = "n8_sde_seed0.jsonl"
MAX_PASSES = 3


def is_mistake(metrics) -> bool:

    return metrics[0] < 1 or metrics[1] < 1 or metrics[2] == 0


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def check_header(run_log: Path, policy: str, eta: float, sde_steps: int, data: Path) -> None:

    lines = run_log.read_text(encoding="utf-8").splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith("planning eval of ")]
    for i in heads:
        evaluated = re.split(r" \(code @ |: N in ", lines[i][len("planning eval of "):])[0]
        sampler = re.search(r"SDE eta (\S+) on the last (\d+) steps", lines[i])
        ok = (os.path.realpath(evaluated) == os.path.realpath(policy) and "candidates sde, PDM of all candidates 1" in lines[i]
              and sampler is not None and float(sampler[1]) == eta and int(sampler[2]) == sde_steps
              and os.path.realpath(lines[i + 1].split(" + ")[0].strip()) == os.path.realpath(data))
        if not ok:
            raise SystemExit(f"{run_log}: a probe of another policy, sampler or data:\n{lines[i]}\n{lines[i + 1]}")
    if not heads:
        raise SystemExit(f"{run_log}: no run_planning_eval.sh header")


def round_updates(scenes: int, scenes_per_update: int, round_to: int, min_updates: int, max_updates: int) -> int:

    one_pass = GRPO_UPDATES * scenes / scenes_per_update
    return math.ceil(min(max_updates, max(min_updates, one_pass), MAX_PASSES * one_pass) / round_to) * round_to


def plan_round(scenes: int, args) -> dict:

    least = math.ceil(args.round_to * args.scenes_per_update / (MAX_PASSES * GRPO_UPDATES))
    updates = round_updates(scenes, args.scenes_per_update, args.round_to, args.min_updates, args.max_updates) if scenes >= least else 0
    return {"updates": updates, "min_scenes": least}


def build(args) -> None:
    failure_set, done = args.out / "failure_set", args.out / "failure_set.json"
    if done.exists():
        built = json.loads(done.read_text(encoding="utf-8"))
        if os.path.realpath(built["policy"]) != os.path.realpath(args.policy) or (built["eta"], built["sde_steps"]) != (args.eta, args.sde_steps):
            raise SystemExit(f"{done} was built from another policy or sampler; remove it and {failure_set} to rebuild")
        plan = plan_round(built["failure_set"], args)
        if any(built[key] != value for key, value in plan.items()):
            built.update(plan)
            done.write_text(json.dumps(built), encoding="utf-8")
        report(built)
        return
    scenes = {}
    rng = random.Random(0)
    for p, part in enumerate(args.parts):
        probe = args.probe / f"part{p}"
        check_header(probe / "run.log", args.policy, args.eta, args.sde_steps, part)
        files = sorted(part.glob("sample_*.pkl"))
        rows = records(probe / PROBE)
        assert [row["index"] for row in rows] == list(range(len(files))), f"{probe / PROBE}: {len(rows)} records for {len(files)} samples"
        for row in rng.sample(rows, min(5, len(rows))):
            with open(files[row["index"]], "rb") as handle:
                token = str(pickle.load(handle).get("metadata", {}).get("scene_token", ""))
            assert token == row["scene_token"], (files[row["index"]], token, row["scene_token"])
        for row in rows:
            plans = row["candidates"]
            scenes[row["scene_token"]] = (os.path.realpath(files[row["index"]]), plans["pdm_metrics"], plans["pdm_score"])
    groups = {name: [] for name in ("safe", "mixed", "unsafe")}
    det_unsafe, det_metric = [], np.zeros(3, dtype=int)
    for token, (_, metrics, _) in scenes.items():
        mistakes = sum(map(is_mistake, metrics))
        groups["safe" if mistakes == 0 else "unsafe" if mistakes == len(metrics) else "mixed"].append(token)
        if is_mistake(metrics[0]):
            det_unsafe.append(token)
            det_metric += [metrics[0][0] < 1, metrics[0][1] < 1, metrics[0][2] == 0]
    mixed = sorted(groups["mixed"])
    previous = None
    if args.previous:
        before = json.loads(args.previous.read_text(encoding="utf-8"))
        old, new = set(before["failure_set_tokens"]), set(mixed)
        previous = {"stayed": len(new & old), "left": len(old - new), "entered": len(new - old),
                    "deterministic_regressions": len(set(det_unsafe) - set(before["deterministic_unsafe_tokens"]))}
    shutil.rmtree(failure_set, ignore_errors=True)
    failure_set.mkdir(parents=True)
    for i, path in enumerate(sorted(scenes[token][0] for token in mixed)):
        (failure_set / f"sample_{i:06d}.pkl").symlink_to(path)
    built = {
        "round": args.round, "policy": args.policy, "eta": args.eta, "sde_steps": args.sde_steps, "probe": str(args.probe),
        "scenes": len(scenes), "counts": {name: len(tokens) for name, tokens in groups.items()},
        "deterministic": {"pdms": float(np.mean([scores[0] for _, _, scores in scenes.values()])), "unsafe": len(det_unsafe),
                          **dict(zip(("nc", "dac", "ttc"), map(int, det_metric)))},
        "plans_pdms": float(np.mean([scores for _, _, scores in scenes.values()])), "previous": previous,
        "failure_set": len(mixed), **plan_round(len(mixed), args),
        "failure_set_tokens": mixed, "deterministic_unsafe_tokens": sorted(det_unsafe),
    }
    done.write_text(json.dumps(built), encoding="utf-8")
    report(built)


def report(built: dict) -> None:
    counts, det, prev = built["counts"], built["deterministic"], built["previous"]
    print(f"round {built['round']} probe of {built['policy']}: {built['scenes']} scenes, all safe {counts['safe']}, mixed "
          f"{counts['mixed']}, all unsafe {counts['unsafe']}; deterministic plan PDMS {det['pdms']:.4f}, unsafe {det['unsafe']} "
          f"(NC {det['nc']}, DAC {det['dac']}, TTC {det['ttc']}); every plan's PDMS {built['plans_pdms']:.4f}")
    if prev:
        print(f"failure set vs the previous round: stayed {prev['stayed']}, left {prev['left']}, entered {prev['entered']}; "
              f"deterministic plans newly unsafe {prev['deterministic_regressions']}")
    print(f"failure set {built['failure_set']} scenes" + ("" if built["updates"] else f": fewer than {built['min_scenes']}, the loop stops"))
    print(f"updates {built['updates']}")


def n8_stats(path: Path) -> dict:

    rows = records(path)
    plans = np.array([row["candidates"]["pdm_score"] for row in rows])
    metrics = np.array([row["pdm_metrics"] for row in rows])
    return {"pdms": float(np.mean([row["pdm_score"] for row in rows])), "cand0": float(plans[:, 0].mean()),
            "mean": float(plans.mean()), "oracle": float(plans.max(1).mean()), "nc": float((metrics[:, 0] < 1).mean()),
            "dac": float((metrics[:, 1] < 1).mean()), "ttc": float((metrics[:, 2] == 0).mean()), "ep": float(metrics[:, 3].mean())}


def last_state(grpo_dir: Path) -> Path:
    return max(grpo_dir.glob("grpo_step_*.pt"), key=lambda path: int(path.stem.rsplit("_", 1)[1]))


def decisions(run_root: Path, start: str, start_n8: Path) -> list[dict]:

    anchor, best, out, r = start, n8_stats(start_n8)["pdms"], [], 1
    while (run_root / f"round{r}" / "navtest" / PROBE).exists():
        n8 = n8_stats(run_root / f"round{r}" / "navtest" / PROBE)
        accepted = n8["pdms"] > best
        if accepted:
            anchor, best = str(run_root / f"round{r}" / "grpo" / "grpo.pt"), n8["pdms"]
        state = None if accepted else last_state(run_root / f"round{r}" / "grpo")
        out.append({"round": r, "n8": n8, "accepted": accepted, "anchor": anchor, "best": best, "state": state})
        r += 1
    return out


def anchor(args) -> None:
    done = [d for d in decisions(args.run_root, args.start, args.start_n8) if d["round"] < args.round]
    last = done[-1] if done else {"anchor": args.start, "state": None, "best": n8_stats(args.start_n8)["pdms"]}
    print(last["anchor"], last["state"] or "-", f"{last['best']:.6f}")


def train_stats(train_log: Path) -> str:
    rows = []
    for line in train_log.open(encoding="utf-8", errors="replace") if train_log.exists() else []:
        if " mode=grpo " in line:
            rows.append(dict(item.split("=", 1) for item in line.split() if "=" in item))
    if not rows:
        return "GRPO: no updates logged"
    mean = lambda key: np.mean([float(row[key]) for row in rows])
    return (f"GRPO steps {rows[0]['step']}-{rows[-1]['step']}: tied {mean('tied'):.3f}, PDMS {mean('pdms'):.4f}, NC {mean('nc'):.3f}, "
            f"DAC {mean('dac'):.3f}, TTC {mean('ttc'):.3f}")


def summary(args) -> None:
    start = n8_stats(args.start_n8)
    print(f"start {args.start}: navtest N=8 PDMS {start['pdms']:.4f} (candidate 0 {start['cand0']:.4f}, oracle {start['oracle']:.4f})")
    rounds = {d["round"]: d for d in decisions(args.run_root, args.start, args.start_n8)}
    for path in sorted(args.run_root.glob("round*/failure_set.json"), key=lambda p: int(p.parent.name[5:])):
        built = json.loads(path.read_text(encoding="utf-8"))
        print(f"== round {built['round']}")
        report(built)
        print(train_stats(path.parent / "grpo" / "train.log"))
        d = rounds.get(built["round"])
        if d:
            n8 = d["n8"]
            print(f"navtest N=8: PDMS {n8['pdms']:.4f}, candidate 0 {n8['cand0']:.4f}, candidates' mean {n8['mean']:.4f}, oracle "
                  f"{n8['oracle']:.4f}; NC<1 {n8['nc']:.4f}, DAC<1 {n8['dac']:.4f}, TTC=0 {n8['ttc']:.4f}, EP {n8['ep']:.4f} -> "
                  + ("new anchor" if d["accepted"] else f"anchor stays {d['anchor']} ({d['best']:.4f}), its adapters continue"))
    final = list(rounds.values())[-1]["anchor"] if rounds else args.start
    print(f"anchor (best navtest N=8): {final}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--round", type=int, required=True)
    b.add_argument("--policy", required=True, help="checkpoint that was probed")
    b.add_argument("--probe", type=Path, required=True, help="probe folder of the round (part<p>/n8_sde_seed0.jsonl and run.log)")
    b.add_argument("--parts", type=Path, nargs="+", required=True, help="navtrain part folders, in the order of the probe's part<p>")
    b.add_argument("--eta", type=float, required=True)
    b.add_argument("--sde-steps", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--previous", type=Path, default=None, help="failure_set.json of the previous round")
    b.add_argument("--scenes-per-update", type=int, required=True)
    b.add_argument("--round-to", type=int, required=True)
    b.add_argument("--min-updates", type=int, default=2000)
    b.add_argument("--max-updates", type=int, default=4000)
    for name in ("anchor", "summary"):
        s = sub.add_parser(name)
        s.add_argument("--run-root", type=Path, required=True)
        s.add_argument("--start", required=True)
        s.add_argument("--start-n8", type=Path, required=True)
        if name == "anchor":
            s.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    {"build": build, "anchor": anchor, "summary": summary}[args.command](args)


if __name__ == "__main__":
    main()

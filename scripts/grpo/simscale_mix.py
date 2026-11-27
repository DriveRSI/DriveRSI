import argparse
import json
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from failure_set import PROBE, check_header, is_mistake, records

MAX_REPEAT = 6
GROUPS = ("strict", "evaluator", "policy")

cli = argparse.ArgumentParser()
cli.add_argument("--policy", required=True, help="checkpoint that was probed (the starting point of post-training)")
cli.add_argument("--probe", type=Path, required=True, help="folder of the r<round>_part<p> probe outputs")
cli.add_argument("--data", type=Path, required=True, help="folder of the r<round>_part<p> samples and the cache_r<round> metric caches")
cli.add_argument("--rounds", type=int, nargs="+", required=True)
cli.add_argument("--parts", type=int, default=6)
cli.add_argument("--eta", type=float, required=True)
cli.add_argument("--sde-steps", type=int, required=True)
cli.add_argument("--tau", type=float, default=0.02, help="PDMS gap of the strict group (GRPO's tie threshold)")
cli.add_argument("--replay", type=Path, required=True, help="training links of the previous round (sample_*.pkl)")
cli.add_argument("--total", type=int, default=40000, help="number of training links (STEPS x 8 scenes per update, one pass)")
cli.add_argument("--shares", type=float, nargs=4, default=(0.10, 0.30, 0.30, 0.30), metavar=("STRICT", "EVALUATOR", "POLICY", "REPLAY"))
cli.add_argument("--out", type=Path, required=True)
cli.add_argument("--navtrain-cache", type=Path)
cli.add_argument("--cache-out", type=Path)
cli.add_argument("--count", action="store_true", help="only print the group sizes")
args = cli.parse_args()

groups = {name: [] for name in GROUPS}
stats = {"scenes": 0, "all_safe": 0, "all_unsafe": 0, "pick": 0.0, "cand0": 0.0, "oracle": 0.0}
check = random.Random(1)
for r in args.rounds:
    for p in range(args.parts):
        probe, part = args.probe / f"r{r}_part{p}", args.data / f"r{r}_part{p}"
        check_header(probe / "run.log", args.policy, args.eta, args.sde_steps, part)
        files = sorted(part.glob("sample_*.pkl"))
        rows = records(probe / PROBE)
        assert sorted(row["index"] for row in rows) == list(range(len(files))), f"{probe / PROBE}: {len(rows)} records for {len(files)} samples"
        for row in check.sample(rows, min(5, len(rows))):
            with open(files[row["index"]], "rb") as handle:
                token = str(pickle.load(handle)["metadata"]["scene_token"])
            assert token == row["scene_token"], (files[row["index"]], token, row["scene_token"])
        for row in rows:
            plans = row["candidates"]
            pick = int(np.argmax(plans["utility"]))
            scores, unsafe = plans["pdm_score"], [is_mistake(m) for m in plans["pdm_metrics"]]
            stats["scenes"] += 1
            stats["all_safe"] += not any(unsafe)
            stats["all_unsafe"] += all(unsafe)
            stats["pick"] += scores[pick]
            stats["cand0"] += scores[0]
            stats["oracle"] += max(scores)
            target = os.path.realpath(files[row["index"]])
            if scores[pick] < scores[0] - args.tau or (unsafe[pick] and not unsafe[0]):
                groups["strict"].append(target)
            elif scores[pick] < scores[0]:
                groups["evaluator"].append(target)
            elif any(unsafe) and not all(unsafe):
                groups["policy"].append(target)
for key in ("pick", "cand0", "oracle"):
    stats[key] /= max(stats["scenes"], 1)

links = {name: round(share * args.total) for name, share in zip(GROUPS + ("replay",), args.shares)}
surplus = max(0, links["strict"] - MAX_REPEAT * len(groups["strict"]))
links["strict"] -= surplus
links["evaluator"] += surplus // 2
links["policy"] += surplus - surplus // 2
sim_scenes, sim_links = sum(len(groups[name]) for name in GROUPS), sum(links[name] for name in GROUPS)
print(f"rounds {args.rounds}: {stats['scenes']} scenes, pick {stats['pick']:.4f} / candidate 0 {stats['cand0']:.4f} / oracle "
      f"{stats['oracle']:.4f}; all 8 safe {stats['all_safe']}, all 8 unsafe {stats['all_unsafe']}")
for name in GROUPS:
    n = len(groups[name])
    print(f"  {name:7s} {n:6d} scenes ({100 * n / max(stats['scenes'], 1):.2f}%) -> {links[name]:6d} links ({links[name] / max(n, 1):.2f} passes)")
print(f"  replay  {links['replay']:6d} links from {args.replay}")
print(f"SimScale {sim_scenes} scenes -> {sim_links} links: {sim_links / max(sim_scenes, 1):.2f} passes on average "
      f"({'enough' if sim_links <= 3 * sim_scenes else 'more than 3: probe another round'}); strict surplus moved {surplus}")
if args.count:
    sys.exit(0)

assert all(groups[name] for name in ("evaluator", "policy")), "an empty group"
if args.out.exists():
    raise SystemExit(f"{args.out} exists; remove it to rebuild")
rng = random.Random(0)
samples = []
for name in GROUPS:
    scenes, n = sorted(groups[name]), links[name]
    rng.shuffle(scenes)
    samples += scenes[:n] if len(scenes) >= n else [scenes[i % len(scenes)] for i in range(n)] if scenes else []
samples += [os.path.realpath(p) for p in rng.sample(sorted(args.replay.glob("sample_*.pkl")), links["replay"])]
args.out.mkdir(parents=True)
for i, target in enumerate(samples):
    (args.out / f"sample_{i:06d}.pkl").symlink_to(target)
csvs = [args.navtrain_cache / "metadata"] + [args.data / f"cache_r{r}" / "metadata" for r in args.rounds]
csvs = [sorted(d.glob("*.csv")) for d in csvs]
assert all(len(found) == 1 for found in csvs), f"one csv per cache (MetricCacheLoader reads the first): {csvs}"
tables = [found[0].read_text(encoding="utf-8").splitlines() for found in csvs]
rows = [line for table in tables for line in table[1:] if line.strip()]
tokens = {line.split("/")[-2] for line in rows}
(args.cache_out / "metadata").mkdir(parents=True)
(args.cache_out / "metadata" / "merged.csv").write_text("\n".join([tables[0][0]] + rows) + "\n", encoding="utf-8")
summary = {"policy": args.policy, "rounds": args.rounds, "tau": args.tau, "total": args.total, "shares": list(args.shares),
           "groups": {name: len(groups[name]) for name in GROUPS}, "links": links, "strict_surplus": surplus, **stats,
           "cache_rows": len(rows), "cache_tokens": len(tokens)}
args.out.with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"{len(samples)} links -> {args.out}; merged cache {len(rows)} rows ({len(tokens)} tokens) -> {args.cache_out}")

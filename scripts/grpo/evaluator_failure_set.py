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

cli = argparse.ArgumentParser()
cli.add_argument("--policy", required=True, help="checkpoint that was probed; its evaluator is the one to train")
cli.add_argument("--probe", type=Path, nargs="+", required=True, help="probe folders, one per part, in the order of --parts")
cli.add_argument("--parts", type=Path, nargs="+", required=True)
cli.add_argument("--pool", type=Path, nargs="+", required=True, help="navtrain parts from which the random scenes are drawn")
cli.add_argument("--eta", type=float, required=True)
cli.add_argument("--sde-steps", type=int, required=True)
cli.add_argument("--rule", choices=("cand0", "strict", "best", "cand0_mixed"), default="cand0",
                 help="cand0: the selected candidate scores below candidate 0; strict: it scores more than --tau below "
                      "candidate 0, or is unsafe while candidate 0 is safe; best: it is unsafe while another candidate "
                      "is safe, or scores more than --tau below the best; cand0_mixed: cand0, or the scene is in the "
                      "policy failure set")
cli.add_argument("--tau", type=float, default=0.02, help="PDMS gap below which two candidates tie (--rule strict / best)")
cli.add_argument("--random-frac", type=float, default=0.5, help="share of random scenes in the training data")
cli.add_argument("--out", type=Path, required=True)
args = cli.parse_args()
assert len(args.probe) == len(args.parts), "one probe dir per part"
out = args.out / "train_data"
if out.exists():
    raise SystemExit(f"{out} exists; remove it to rebuild")

rng = random.Random(0)
failure_set, stats = set(), {"scenes": 0, "unsafe_pick": 0, "below_best": 0, "pick_below_cand0": 0, "pick_other": 0,
                          "mixed": 0, "mixed_and_below_cand0": 0, "pick": 0.0, "cand0": 0.0, "oracle": 0.0}
for probe, part in zip(args.probe, args.parts):
    check_header(probe / "run.log", args.policy, args.eta, args.sde_steps, part)
    files = sorted(part.glob("sample_*.pkl"))
    rows = records(probe / PROBE)
    assert sorted(row["index"] for row in rows) == list(range(len(files))), f"{probe / PROBE}: {len(rows)} records for {len(files)} samples"
    for row in rng.sample(rows, min(5, len(rows))):
        with open(files[row["index"]], "rb") as handle:
            token = str(pickle.load(handle).get("metadata", {}).get("scene_token", ""))
        assert token == row["scene_token"], (files[row["index"]], token, row["scene_token"])
    for row in rows:
        plans = row["candidates"]
        pick = int(np.argmax(plans["utility"]))
        scores, unsafe = plans["pdm_score"], [is_mistake(m) for m in plans["pdm_metrics"]]
        bad_pick = unsafe[pick] and not all(unsafe)
        below = scores[pick] < max(scores) - args.tau
        below_cand0 = scores[pick] < scores[0]
        mixed = 0 < sum(unsafe) < len(unsafe)
        stats["scenes"] += 1
        stats["mixed"] += mixed
        stats["mixed_and_below_cand0"] += mixed and below_cand0
        stats["unsafe_pick"] += bad_pick
        stats["below_best"] += below
        stats["pick_below_cand0"] += below_cand0
        stats["pick_other"] += pick != 0
        stats["pick"] += scores[pick]
        stats["cand0"] += scores[0]
        stats["oracle"] += max(scores)
        rule = {"cand0": below_cand0, "best": bad_pick or below, "cand0_mixed": below_cand0 or mixed,
                "strict": scores[pick] < scores[0] - args.tau or (unsafe[pick] and not unsafe[0])}
        if rule[args.rule]:
            failure_set.add(os.path.realpath(files[row["index"]]))
for key in ("pick", "cand0", "oracle"):
    stats[key] /= max(stats["scenes"], 1)
pool = sorted({os.path.realpath(p) for part in args.pool for p in part.glob("sample_*.pkl")} - failure_set)
extra = set(rng.sample(pool, min(round(len(failure_set) * args.random_frac / (1 - args.random_frac)), len(pool))))
out.mkdir(parents=True)
for i, target in enumerate(sorted(failure_set | extra)):
    (out / f"sample_{i:06d}.pkl").symlink_to(target)
built = {"policy": args.policy, "eta": args.eta, "sde_steps": args.sde_steps, "rule": args.rule, "tau": args.tau,
         "random_frac": args.random_frac,
         "probe": [str(p) for p in args.probe], "failure_set": len(failure_set), "random": len(extra),
         "train_data": len(failure_set | extra), **stats}
(args.out / "evaluator_failure_set.json").write_text(json.dumps(built, indent=1), encoding="utf-8")
n = max(stats["scenes"], 1)
print(f"probe {stats['scenes']} scenes: pick {stats['pick']:.4f} / candidate 0 {stats['cand0']:.4f} / oracle {stats['oracle']:.4f}; "
      f"picks other than candidate 0 {100 * stats['pick_other'] / n:.1f}%, pick below candidate 0 {100 * stats['pick_below_cand0'] / n:.1f}%")
print(f"evaluator failure set ({args.rule}) {len(failure_set)} scenes (pick below candidate 0 {stats['pick_below_cand0']}, unsafe pick with a "
      f"safe candidate {stats['unsafe_pick']}, more than {args.tau} below the best {stats['below_best']}, mixed groups "
      f"{stats['mixed']} of which {stats['mixed_and_below_cand0']} also below candidate 0) + {len(extra)} random -> {out} "
      f"({len(failure_set | extra)} scenes)")

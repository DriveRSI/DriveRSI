from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

METRICS = ["NC", "DAC", "TTC", "EP", "DDC", "C"]


def aggregate(m: np.ndarray) -> np.ndarray:
    return m[..., 0] * m[..., 1] * (5 * m[..., 2] + 5 * m[..., 3] + 2 * m[..., 5]) / 12


def bce(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def summarize_training(log: Path) -> None:
    lines = log.read_text(encoding="utf-8", errors="ignore").splitlines()
    per_mode: dict[tuple[str, str], list[float]] = {}
    for line in lines:
        match = re.search(r"step=(\d+) stage=\d+ mode=(\w+) (.*?) grad_norm", line)
        if match:
            for key, value in re.findall(r"(loss_\w+)=([-\w.+]+)", match.group(3)):
                per_mode.setdefault((match.group(2), key), []).append(float(value))
    print(f"\n[{log.stem}] skipped updates: {sum('update skipped' in line for line in lines)}")
    for (mode, key), values in sorted(per_mode.items()):
        k = max(1, len(values) // 10)
        print(f"  {mode:5s} {key:14s} steps {len(values):6d}  first 10% {np.mean(values[:k]):.4f}  last 10% {np.mean(values[-k:]):.4f}")


def summarize_rollout(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    y = np.asarray([row["pdm_metrics"] for row in rows], dtype=np.float64)
    pdms = np.asarray([row["pdm_score"] for row in rows], dtype=np.float64)
    means = ", ".join(f"{name} {100 * y[:, i].mean():.2f}" for i, name in enumerate(METRICS) if name != "DDC")
    print(f"\n[{path.parent.name}] {len(rows)} scenes ({path.name})")
    print(f"  rollout PDMS {100 * pdms.mean():.2f} | {means}")
    if "scores" not in rows[0]:
        return
    p = np.asarray([row["scores"] for row in rows], dtype=np.float64)
    u = np.asarray([row["utility"] for row in rows], dtype=np.float64)
    for i, name in enumerate(METRICS):
        line = f"  Evaluator {name:3s} label mean {y[:, i].mean():.3f}  BCE {bce(p[:, i], y[:, i]).mean():.3f}  floor {bce(y[:, i], y[:, i]).mean():.3f}"
        if name == "EP":
            line += f"  MAE {np.abs(p[:, i] - y[:, i]).mean():.3f}"
        else:
            line += f"  failures {(y[:, i] < 1).sum():5d}  AUC {auc(p[:, i], y[:, i] >= 1):.3f}"
        print(line)
    ok = y[:, 0] * y[:, 1] > 0
    print(f"  Evaluator EP  on the {ok.sum()} scenes with NC x DAC > 0: label mean {y[ok, 3].mean():.3f}  "
          f"BCE {bce(p[ok, 3], y[ok, 3]).mean():.3f}  floor {bce(y[ok, 3], y[ok, 3]).mean():.3f}  MAE {np.abs(p[ok, 3] - y[ok, 3]).mean():.3f}")
    diff, diff_median = np.abs(u - pdms) * 100, np.abs(np.median(pdms) - pdms) * 100
    print(f"  Evaluator |u - PDMS| mean {diff.mean():.2f} pts (median constant {diff_median.mean():.2f}), "
          f"within 2 pts {(diff <= 2).sum()}/{len(rows)} (median constant {(diff_median <= 2).sum()}), corr {np.corrcoef(u, pdms)[0, 1]:.3f}")
    for low, high in ((0.95, 1.01), (0.8, 0.95), (0.0, 0.8)):
        mask = (pdms >= low) & (pdms < high)
        if mask.any():
            print(f"    PDMS [{low}, {min(high, 1.0)}]: {mask.sum():5d} scenes, mean |u - PDMS| {diff[mask].mean():.2f} pts, mean u {u[mask].mean():.3f}")


def main() -> None:
    run = Path(sys.argv[1])
    for stage in ("stage1", "stage2"):
        if (run / f"train_{stage}.log").exists():
            summarize_training(run / f"train_{stage}.log")
        for path in sorted((run / f"eval_{stage}").glob("*_rollout.jsonl")):
            summarize_rollout(path)


if __name__ == "__main__":
    main()

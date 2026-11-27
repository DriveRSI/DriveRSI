import math, os, sys
from pathlib import Path

first, second, part, out = map(Path, sys.argv[1:])
in_part = {os.path.realpath(p) for p in part.glob("sample_*.pkl")}
targets = {os.path.realpath(p) for p in first.glob("sample_*.pkl")}
targets |= {t for t in (os.path.realpath(p) for p in second.glob("sample_*.pkl")) if t not in in_part}
out.mkdir(parents=True)
for i, target in enumerate(sorted(targets)):
    (out / f"sample_{i:06d}.pkl").symlink_to(target)
one_pass = 4 * len(targets) / 8
updates = 500 * math.ceil(min(4000, max(2000, one_pass), 3 * one_pass) / 500)
print(f"{len(targets)} scenes -> {out}; updates {updates}")

import argparse
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path, help="folder of the files to split")
parser.add_argument("parts", type=int, help="number of parts; part p links the sorted files [p::parts]")
parser.add_argument("prefix", help="output folders <prefix>0 ... <prefix>N-1")
parser.add_argument("--pattern", default="sample_*.pkl", help="files to split (default: the samples of process_data.py)")
args = parser.parse_args()

files = sorted(args.source.glob(args.pattern))
if not files:
    raise SystemExit(f"no {args.pattern} in {args.source}")
for p in range(args.parts):
    part = Path(f"{args.prefix}{p}")
    part.mkdir(parents=True, exist_ok=True)
    for file in files[p::args.parts]:
        link = part / file.name
        if not os.path.lexists(link):
            os.symlink(file.resolve(), link)
    print(f"{part}: {len(files[p::args.parts])} files")

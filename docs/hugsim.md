# HUGSIM

Zero-shot closed-loop evaluation on the HUGSIM prechallenge345 scenarios with
[HUGSIM_garage](https://github.com/valeoai/HUGSIM_garage) (`before_fixes`, ground-truth navigation commands).

## Setup

Install HUGSIM_garage and download the benchmark data following its README. Set `HUGSIM_GARAGE` to the checkout and
`HUGSIM_DATA` to the data folder.

## Run

```bash
CHECKPOINT=<checkpoint> HUGSIM_GARAGE=<garage> HUGSIM_DATA=<data> bash hugsim/run_hugsim.sh
```

Options: `GPUS` (default: all 8), `SLOTS` (model servers per GPU, default 2, about 25 GB each), `AGENT` (run name),
`HUGSIM_OUT` (default `runs/hugsim`). The HD-Score is written to `score_<agent>.txt`.

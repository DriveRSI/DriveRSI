# Evaluation

## NAVSIM navtest (PDMS)

```bash
NUM_CANDIDATES=1 bash scripts/eval/run_planning_eval.sh <checkpoint>      # single trajectory
NUM_CANDIDATES=8 CANDIDATE_SAMPLER=sde CANDIDATE_ETA=0.5 PDM_ALL=1 \
  bash scripts/eval/run_planning_eval.sh <checkpoint>                     # best-of-8
```

## NAVSIM v2 (EPDMS)

Requirements:

- `NAVSIM_V2_ROOT`: an official NAVSIM v2 checkout.
- `EPDMS_METRIC_CACHE`: the NAVSIM v2 metric cache of navtest or navhard.
- For navhard: the processed samples `DRIVERSI_DATA/navsim_navhard_two_stage` (`process_data.py` with
  `--synthetic-scenes-path` and `--synthetic-sensor-blobs-path`) and the synthetic scenes `NAVHARD_SYNTHETIC`.

```bash
EPDMS_MODEL=<checkpoint> EPDMS_RUN=<name> python scripts/eval/eval_epdms.py navtest 1    # navtest EPDMS
EPDMS_MODEL=<checkpoint> EPDMS_RUN=<name> python scripts/eval/eval_epdms.py navhard 1    # navhard two-stage EPDMS
```

## HUGSIM

See `docs/hugsim.md`.

## Inference latency

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:src python scripts/eval/latency.py --checkpoint <checkpoint>
```

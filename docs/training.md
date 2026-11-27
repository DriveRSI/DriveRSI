# Training

Run from the repository root. Data are read from `DRIVERSI_DATA` (default `data/`), outputs go to `DRIVERSI_RUNS`
(default `runs/`).

## Pre-training

Download `video_init/` from [Hugging Face](https://huggingface.co/DriveRSI/DriveRSI) to `checkpoints/video_init`.

```bash
PYTHONPATH=.:src python scripts/build_init_payload.py --output checkpoints/init_payload.pt
PAYLOAD=checkpoints/init_payload.pt bash scripts/run_stage12.sh
```

The final checkpoint is `runs/pretrain/stage2.pt`.

## Post-training on navtrain

```bash
START=runs/pretrain/stage2.pt ETA=0.3 BETA=100 CONSENSUS=1 EVALUATOR_LR=1e-5 RUN=navtrain \
  bash scripts/grpo/run_loop.sh
```

Each round probes navtrain, builds the failure sets, and post-trains the policy and the evaluator.

## Post-training with SimScale

```bash
export SIMSCALE_DATA=<SimScale data> SIMSCALE=<output folder> PROBE=<probe folder>
bash scripts/grpo/prepare_simscale.sh 0 1
for r in 0 1; do for p in 0 1 2 3 4 5; do
  NUM_CANDIDATES=8 CANDIDATE_SAMPLER=sde CANDIDATE_ETA=0.7 PDM_ALL=1 EVAL_DATA=$SIMSCALE/r${r}_part${p} \
    EVAL_METRIC_CACHE=$SIMSCALE/cache_r${r} OUT_DIR=$PROBE/r${r}_part${p} bash scripts/eval/run_planning_eval.sh <ckpt>
done; done
python scripts/grpo/simscale_mix.py --policy <ckpt> --probe $PROBE --data $SIMSCALE --rounds 0 1 --eta 0.7 --sde-steps 7 \
  --replay <last navtrain round>/failure_set --out <train dir> --navtrain-cache $DRIVERSI_DATA/metric_cache_navtrain \
  --cache-out <merged cache>
INIT=<ckpt> TRAIN_DATA=<train dir> METRIC_CACHE=<merged cache> ETA=0.7 BETA=43 CONSENSUS=1 EVALUATOR_LR=1e-5 \
  RUN=simscale bash scripts/grpo/run_grpo.sh
```

`<ckpt>` is the best checkpoint of the navtrain post-training (last line of its `summary.txt`).

## Released checkpoints

The released checkpoints follow the schedule in the appendix of the paper:

- Round 0 (eta 0.3): `run_grpo.sh` on the human-gap scenes
  (`navsim/planning/script/config/common/train_test_split/scene_filter/navtrain_human_gap.yaml`).
- Rounds 1–2 (eta 0.3): policy only; in round 1 the evaluator is retrained with `scripts/grpo/run_evaluator.sh`.
- Two joint rounds (eta 0.5, beta 60): policy and evaluator failure sets (`scripts/grpo/evaluator_failure_set.py`,
  `scripts/grpo/merge_failure_sets.py`) with `CONSENSUS=1 EVALUATOR_LR=1e-5 ROUTED=1`.
- SimScale round (eta 0.7): as above.

Some checkpoints combine the policy and the evaluator of two runs (`scripts/grpo/splice_evaluator.py`).

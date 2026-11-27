# DriveRSI: Recursive Self-Improvement of World Action Models for End-to-end Autonomous Driving

[Project page](https://driversi.github.io/) | [Models](https://huggingface.co/DriveRSI/DriveRSI)

<p align="center">
  <img src="assets/framework.png" alt="DriveRSI framework" width="100%">
</p>

DriveRSI is a recursive self-improvement framework that unifies the policy, the simulator and the evaluator in a single
world action model.

| Benchmark | Metric | DriveRSI | DriveRSI-Scale |
|---|---|---|---|
| NAVSIM navtest (v1), single trajectory | PDMS | 92.0 | 92.1 |
| NAVSIM navtest (v1), best-of-8 | PDMS | 92.1 | 92.2 |
| NAVSIM navtest (v2) | EPDMS | 91.7 | 91.8 |
| NAVSIM navhard, two-stage | EPDMS | 36.4 | 40.1 |
| HUGSIM prechallenge345, zero-shot closed loop | HD-Score | 38.8 | 45.1 |

DriveRSI-Scale is also trained on the synthetic scenes of SimScale.

## Installation

```bash
conda env create -f environment.yml
conda activate driversi
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126
```

## Data

Download NAVSIM following its instructions and set `OPENSCENE_DATA_ROOT`. Then process the samples and build the
metric caches:

```bash
export PYTHONPATH=.:src DRIVERSI_DATA=$PWD/data
python src/navsim/process_data.py --image-paths --output-path $DRIVERSI_DATA/navsim_navtrain \
    --scene-filter-config navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml
python src/navsim/process_data.py --image-paths --output-path $DRIVERSI_DATA/navsim_navtest \
    --navsim-log-path $OPENSCENE_DATA_ROOT/navsim_logs/test --sensor-blobs-path $OPENSCENE_DATA_ROOT/sensor_blobs/test \
    --scene-filter-config navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml

export NUPLAN_MAPS_ROOT=$OPENSCENE_DATA_ROOT/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
python -m navsim.planning.script.run_metric_caching train_test_split=navtrain metric_cache_path=$DRIVERSI_DATA/metric_cache_navtrain
python -m navsim.planning.script.run_metric_caching train_test_split=navtest metric_cache_path=$DRIVERSI_DATA/metric_cache_navtest
```

For SimScale, see `docs/training.md`.

## Checkpoints

Download [Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) to `checkpoints/wan22_navsim`
and [DINOv2 ViT-S/14](https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m) to
`checkpoints/vit_small_patch14_reg4_dinov2.lvd142m`. DriveRSI checkpoints are on
[Hugging Face](https://huggingface.co/DriveRSI/DriveRSI).

## Evaluation

DriveRSI-Scale:

```bash
# navtest PDMS, single trajectory (92.1)
NUM_CANDIDATES=1 bash scripts/eval/run_planning_eval.sh checkpoints/driversi_scale_navtest.pt
# navtest PDMS, best-of-8 (92.2)
NUM_CANDIDATES=8 CANDIDATE_SAMPLER=sde CANDIDATE_ETA=0.5 PDM_ALL=1 \
  bash scripts/eval/run_planning_eval.sh checkpoints/driversi_scale_navtest.pt
# navtest EPDMS (91.8), setup in docs/evaluation.md
EPDMS_MODEL=checkpoints/driversi_scale_navtest.pt NAVSIM_V2_ROOT=<navsim v2> python scripts/eval/eval_epdms.py navtest 1
# navhard two-stage EPDMS (40.1), setup in docs/evaluation.md
EPDMS_MODEL=checkpoints/driversi_scale_navhard.pt NAVSIM_V2_ROOT=<navsim v2> python scripts/eval/eval_epdms.py navhard 1
# HUGSIM HD-Score (45.1), setup in docs/hugsim.md
CHECKPOINT=checkpoints/driversi_scale_hugsim.pt HUGSIM_GARAGE=<garage> HUGSIM_DATA=<data> bash hugsim/run_hugsim.sh
```

## Training

```bash
# pre-training
PYTHONPATH=.:src python scripts/build_init_payload.py --output checkpoints/init_payload.pt
PAYLOAD=checkpoints/init_payload.pt bash scripts/run_stage12.sh
# post-training on navtrain
START=runs/pretrain/stage2.pt ETA=0.3 BETA=100 CONSENSUS=1 EVALUATOR_LR=1e-5 RUN=navtrain bash scripts/grpo/run_loop.sh
```

## Acknowledgements

This code builds on [OpenWAM](https://github.com/OpenWAM/OpenWAM), [DriveWAM](https://github.com/chenshi3/DriveWAM),
[SimScale](https://github.com/OpenDriveLab/SimScale), [DrivoR](https://github.com/valeoai/DrivoR),
[SimWAM](https://github.com/H-EmbodVis/SimWAM), [NAVSIM](https://github.com/autonomousvision/navsim),
[nuPlan](https://github.com/motional/nuplan-devkit), [Wan2.2](https://github.com/Wan-Video/Wan2.2),
[DINOv2](https://github.com/facebookresearch/dinov2), [Flow-GRPO](https://github.com/yifan123/flow_grpo) and
[HUGSIM](https://github.com/hyzhou404/HUGSIM) / [HUGSIM_garage](https://github.com/valeoai/HUGSIM_garage). We thank
their authors for releasing their code.

## Citation

```bibtex
@article{yang2026driversi,
  title   = {DriveRSI: Recursive Self-Improvement of World Action Models for End-to-end Autonomous Driving},
  author  = {Yang, Zhenjie and Wang, Xinqi and Tian, Haochen and Wang, Caojun and Zhang, Shaofeng and Jia, Xiaosong},
  year    = {2026}
}
```

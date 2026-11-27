#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CODE_ROOT=${REPO_ROOT}
OPENSCENE_DATA_ROOT=${OPENSCENE_DATA_ROOT:?set OPENSCENE_DATA_ROOT to the NAVSIM (OpenScene) data root}
DRIVERSI_DATA=${DRIVERSI_DATA:-${CODE_ROOT}/data}
DRIVERSI_RUNS=${DRIVERSI_RUNS:-${CODE_ROOT}/runs}
TRAIN_DATA=${TRAIN_DATA:-${DRIVERSI_DATA}/navsim_navtrain}
TRAIN_METRIC_CACHE=${TRAIN_METRIC_CACHE:-${DRIVERSI_DATA}/metric_cache_navtrain}
EVAL_DATA=${EVAL_DATA:-${DRIVERSI_DATA}/navsim_navtest}
EVAL_METRIC_CACHE=${EVAL_METRIC_CACHE:-${DRIVERSI_DATA}/metric_cache_navtest}
PAYLOAD=${PAYLOAD:?set PAYLOAD to the output of scripts/build_init_payload.py}
RUN_ROOT=${RUN_ROOT:-${DRIVERSI_RUNS}/pretrain}
STAGE1_STEPS=${STAGE1_STEPS:-16000}
STAGE2_STEPS=${STAGE2_STEPS:-2000}
SAVE_INTERVAL=${SAVE_INTERVAL:-2000}
EVAL1_MODE=${EVAL1_MODE:-wam}
EVAL2_MODE=${EVAL2_MODE:-vm}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-29501}

export OPENSCENE_DATA_ROOT
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}
export NUPLAN_MAP_VERSION=${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

cd "${REPO_ROOT}"
mkdir -p "${RUN_ROOT}"
exec > >(tee -a "${RUN_ROOT}/run.log") 2>&1
TOTAL_STEPS=$((STAGE1_STEPS + STAGE2_STEPS))
echo "run ${RUN_ROOT}: train ${TRAIN_DATA} + ${TRAIN_METRIC_CACHE}, eval ${EVAL_DATA} + ${EVAL_METRIC_CACHE},"
echo "  payload ${PAYLOAD}, steps ${STAGE1_STEPS} + ${STAGE2_STEPS} (checkpoint every ${SAVE_INTERVAL}), eval modes ${EVAL1_MODE} / ${EVAL2_MODE}"

stamp() { while IFS= read -r line; do printf '%(%F %T)T %s\n' -1 "${line}"; done; }

train() {
  local name=$1
  shift
  torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" -m src.navsim.train \
    --dataset-path "${TRAIN_DATA}" --metric-cache-path "${TRAIN_METRIC_CACHE}" --log-interval 1 \
    --save-interval "${SAVE_INTERVAL}" --output "${RUN_ROOT}/${name}.pt" "$@" \
    2>&1 | stamp | tee -a "${RUN_ROOT}/train_${name}.log"
}

evaluate() {
  local output=${RUN_ROOT}/eval_$1/$2_rollout.jsonl
  if [[ -f "${output}" ]]; then
    echo "evaluation finished, skipping: ${output}"
    return
  fi
  mkdir -p "${RUN_ROOT}/eval_$1"
  python -m src.navsim.eval --mode "$2" --dataset-path "${EVAL_DATA}" --checkpoint "${RUN_ROOT}/$1.pt" \
    --metric-cache-path "${EVAL_METRIC_CACHE}" --output "${output}" --num-gpus "${NPROC_PER_NODE}" \
    2>&1 | stamp | tee -a "${RUN_ROOT}/eval_$1/eval.log"
}

latest_periodic() {
  ls -1v "${RUN_ROOT}/$1"_step_*.pt 2>/dev/null | tail -n 1 || true
}

python - "${PAYLOAD}" "${TRAIN_DATA}" "${TRAIN_METRIC_CACHE}" "${EVAL_DATA}" "${EVAL_METRIC_CACHE}" <<'PY'
import pickle
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from navsim.common.dataloader import MetricCacheLoader


def read_token(path):
    with open(path, "rb") as handle:
        return str(pickle.load(handle)["metadata"]["scene_token"])


payload = torch.load(sys.argv[1], map_location="cpu", mmap=True)
assert payload["format"] == "driversi-init-v1", payload["format"]
for data_dir, cache_dir in ((sys.argv[2], sys.argv[3]), (sys.argv[4], sys.argv[5])):
    files = sorted(Path(data_dir).glob("sample_*.pkl"))
    assert files, f"no samples in {data_dir}"
    with ThreadPoolExecutor(32) as pool:
        tokens = list(pool.map(read_token, files))
    cache = MetricCacheLoader(Path(cache_dir)).metric_cache_paths
    missing = sum(token not in cache for token in tokens)
    assert not missing, f"{missing} of {len(tokens)} scenes in {data_dir} have no metric cache in {cache_dir}"
    for path in random.Random(0).sample(files, min(64, len(files))):
        with path.open("rb") as handle:
            sample = pickle.load(handle)
        if "image_paths" in sample:
            root = Path(sample["sensor_blobs_path"])
            absent = [p for p in sample["image_paths"] + sample["scene_image_paths"] if not (root / p).exists()]
            assert not absent, (path, absent[:2])
        else:
            assert tuple(sample["scene_images"].shape) == (4, 672, 1148, 3), path
    kind = "JPEG paths" if "image_paths" in sample else "pixels"
    print(f"inputs OK: {data_dir}: {len(files)} samples ({kind}), all in {cache_dir}")
PY

if [[ -f "${RUN_ROOT}/stage1.pt" ]]; then
  echo "stage 1 finished, skipping training: ${RUN_ROOT}/stage1.pt"
else
  periodic=$(latest_periodic stage1)
  if [[ -n "${periodic}" ]]; then start=(--resume "${periodic}"); else start=(--init-payload "${PAYLOAD}"); fi
  train stage1 "${start[@]}" --steps "${STAGE1_STEPS}" --stage 1
  rm -f "${RUN_ROOT}/stage1_step_${STAGE1_STEPS}.pt"
fi
evaluate stage1 "${EVAL1_MODE}"

if [[ -f "${RUN_ROOT}/stage2.pt" ]]; then
  echo "stage 2 finished, skipping training: ${RUN_ROOT}/stage2.pt"
else
  periodic=$(latest_periodic stage2)
  train stage2 --resume "${periodic:-${RUN_ROOT}/stage1.pt}" --steps "${TOTAL_STEPS}" --stage 2
  rm -f "${RUN_ROOT}/stage2_step_${TOTAL_STEPS}.pt"
fi
evaluate stage2 "${EVAL2_MODE}"

python scripts/summarize_stage12.py "${RUN_ROOT}" 2>&1 | tee "${RUN_ROOT}/summary.txt"
echo "done: ${RUN_ROOT} (run.log, train_stage{1,2}.log, eval_stage{1,2}/eval.log, summary.txt)"

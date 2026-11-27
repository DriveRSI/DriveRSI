#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-evaluator}
CODE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPENSCENE_DATA_ROOT=${OPENSCENE_DATA_ROOT:?set OPENSCENE_DATA_ROOT to the NAVSIM (OpenScene) data root}
DRIVERSI_DATA=${DRIVERSI_DATA:-${CODE_ROOT}/data}
DRIVERSI_RUNS=${DRIVERSI_RUNS:-${CODE_ROOT}/runs}
INIT=${INIT:?set INIT to the RL checkpoint whose policy proposes the candidates}
RUN_ROOT=${RUN_ROOT:-${DRIVERSI_RUNS}/evaluator/${RUN}}
TRAIN_DATA=${TRAIN_DATA:?set TRAIN_DATA to the training scenes (sample_*.pkl)}
METRIC_CACHE=${METRIC_CACHE:-${DRIVERSI_DATA}/metric_cache_navtrain}
STEPS=${STEPS:-5000}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
EXPORT_INTERVAL=${EXPORT_INTERVAL:-1000}
BATCH_SIZE=${BATCH_SIZE:-1}
CANDIDATES=${CANDIDATES:-8}
SDE_STEPS=${SDE_STEPS:-7}
ETA=${ETA:-0.5}
LR=${LR:-1e-5}
PDM_WORKERS=${PDM_WORKERS:-8}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-29503}
for path in "${INIT}" "${TRAIN_DATA}" "${METRIC_CACHE}/metadata"; do
  [[ -e "${path}" ]] || { echo "missing: ${path}" >&2; exit 2; }
done

export OPENSCENE_DATA_ROOT
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}
export NUPLAN_MAP_VERSION=${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

cd "${CODE_ROOT}"
mkdir -p "${RUN_ROOT}"
exec > >(tee -a "${RUN_ROOT}/run.log") 2>&1
echo "evaluator ${RUN}: init ${INIT},"
echo "  train ${TRAIN_DATA}: ${STEPS} updates x ${NPROC_PER_NODE} GPUs x ${BATCH_SIZE} scenes x ${CANDIDATES} candidates," \
  "SDE on the last ${SDE_STEPS} steps, eta ${ETA}, lr ${LR} (state every ${SAVE_INTERVAL}, full every ${EXPORT_INTERVAL});" \
  "outputs ${RUN_ROOT}"

stamp() { while IFS= read -r line; do printf '%(%F %T)T %s\n' -1 "${line}"; done; }

if [[ -f "${RUN_ROOT}/evaluator.pt" ]]; then
  echo "training finished, skipping: ${RUN_ROOT}/evaluator.pt"
else
  periodic=$(ls -1v "${RUN_ROOT}"/evaluator_step_*.pt 2>/dev/null | tail -n 1 || true)
  if [[ -n "${periodic}" ]]; then start=(--resume "${periodic}"); else start=(--init-from "${INIT}"); fi
  echo "start: ${start[*]}"
  torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" -m src.navsim.train \
    --dataset-path "${TRAIN_DATA}" --log-interval 1 --save-interval "${SAVE_INTERVAL}" --output "${RUN_ROOT}/evaluator.pt" \
    --steps "${STEPS}" --train-mode evaluator --batch-size "${BATCH_SIZE}" --evaluator-candidates "${CANDIDATES}" \
    --evaluator-sde-steps "${SDE_STEPS}" --evaluator-eta "${ETA}" --evaluator-lr "${LR}" --evaluator-export-interval "${EXPORT_INTERVAL}" \
    --metric-cache-path "${METRIC_CACHE}" --pdm-workers "${PDM_WORKERS}" \
    "${start[@]}" 2>&1 | stamp | tee -a "${RUN_ROOT}/train.log"
fi
echo "done: ${RUN_ROOT} (run.log, train.log); evaluate with: NUM_CANDIDATES=8 CANDIDATE_SAMPLER=sde PDM_ALL=1 bash scripts/eval/run_planning_eval.sh <export>"

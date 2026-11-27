#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-grpo}
CODE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPENSCENE_DATA_ROOT=${OPENSCENE_DATA_ROOT:?set OPENSCENE_DATA_ROOT to the NAVSIM (OpenScene) data root}
DRIVERSI_DATA=${DRIVERSI_DATA:-${CODE_ROOT}/data}
DRIVERSI_RUNS=${DRIVERSI_RUNS:-${CODE_ROOT}/runs}
INIT=${INIT:?set INIT to the starting checkpoint}
RUN_ROOT=${RUN_ROOT:-${DRIVERSI_RUNS}/grpo/${RUN}}
TRAIN_DATA=${TRAIN_DATA:?set TRAIN_DATA to the training scenes (sample_*.pkl)}
METRIC_CACHE=${METRIC_CACHE:-${DRIVERSI_DATA}/metric_cache_navtrain}
STEPS=${STEPS:-4000}
SAVE_INTERVAL=${SAVE_INTERVAL:-500}
EXPORT_INTERVAL=${EXPORT_INTERVAL:-1000}
BATCH_SIZE=${BATCH_SIZE:-1}
SDE_STEPS=${SDE_STEPS:-7}
ETA=${ETA:-0.3}
BETA=${BETA:-100}
SHARED_NOISE=${SHARED_NOISE:-1}
ANCHOR_WEIGHTS=${ANCHOR_WEIGHTS:-1 1 1}
PROGRESS_WEIGHT=${PROGRESS_WEIGHT:-10}
ADV_EPS=${ADV_EPS:-0.02}
CONSENSUS=${CONSENSUS:-0}
EVALUATOR_LR=${EVALUATOR_LR:-0}
ROUTED=${ROUTED:-0}
SIMULATOR_LR=${SIMULATOR_LR:-0}
ETA_MIX=${ETA_MIX:-}
SIMULATOR_FUTURE_ONLY=${SIMULATOR_FUTURE_ONLY:-0}
POLICY_LR=${POLICY_LR:-}
PDM_WORKERS=${PDM_WORKERS:-8}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-29502}
for path in "${INIT}" "${TRAIN_DATA}" "${METRIC_CACHE}/metadata"; do
  [[ -e "${path}" ]] || { echo "missing: ${path}" >&2; exit 2; }
done

export OPENSCENE_DATA_ROOT
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}
export NUPLAN_MAP_VERSION=${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

options=() note=""
if [[ "${CONSENSUS}" == 1 ]]; then options+=(--grpo-consensus); note+=", consensus"; fi
if [[ "${EVALUATOR_LR}" != 0 ]]; then options+=(--grpo-evaluator-lr "${EVALUATOR_LR}"); note+=", evaluator LR ${EVALUATOR_LR}"; fi
if [[ "${ROUTED}" == 1 ]]; then options+=(--grpo-routed); note+=", routed"; fi
if [[ "${SIMULATOR_LR}" != 0 ]]; then options+=(--grpo-simulator-lora-lr "${SIMULATOR_LR}"); note+=", simulator LoRA LR ${SIMULATOR_LR}"; fi
if [[ -n "${ETA_MIX}" ]]; then options+=(--grpo-eta-mix ${ETA_MIX}); note+=", eta mix ${ETA_MIX}"; fi
if [[ "${SIMULATOR_FUTURE_ONLY}" == 1 ]]; then options+=(--grpo-simulator-lora-future-only); note+=", simulator LoRA on the future only"; fi
if [[ -n "${POLICY_LR}" ]]; then options+=(--grpo-lr "${POLICY_LR}"); note+=", policy LoRA LR ${POLICY_LR}"; fi

cd "${CODE_ROOT}"
mkdir -p "${RUN_ROOT}"
exec > >(tee -a "${RUN_ROOT}/run.log") 2>&1
echo "grpo ${RUN}: init ${INIT},"
echo "  train ${TRAIN_DATA}: ${STEPS} updates x ${NPROC_PER_NODE} GPUs x ${BATCH_SIZE} scenes, last ${SDE_STEPS} steps SDE," \
  "eta ${ETA}, beta ${BETA}, shared noise ${SHARED_NOISE}, anchor weights ${ANCHOR_WEIGHTS}, EP weight ${PROGRESS_WEIGHT}," \
  "tie threshold ${ADV_EPS}${note}" \
  "(state every ${SAVE_INTERVAL}, merged every ${EXPORT_INTERVAL}); outputs ${RUN_ROOT}"

stamp() { while IFS= read -r line; do printf '%(%F %T)T %s\n' -1 "${line}"; done; }

if [[ -f "${RUN_ROOT}/grpo.pt" ]]; then
  echo "training finished, skipping: ${RUN_ROOT}/grpo.pt"
else
  periodic=$(ls -1v "${RUN_ROOT}"/grpo_step_*.pt 2>/dev/null | tail -n 1 || true)
  if [[ -n "${periodic}" ]]; then start=(--resume "${periodic}"); else start=(--init-from "${INIT}"); fi
  if [[ "${SHARED_NOISE}" == 1 ]]; then shared=(--grpo-shared-noise); else shared=(--no-grpo-shared-noise); fi
  echo "start: ${start[*]}"
  torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" -m src.navsim.train \
    --dataset-path "${TRAIN_DATA}" --log-interval 1 --save-interval "${SAVE_INTERVAL}" --output "${RUN_ROOT}/grpo.pt" \
    --steps "${STEPS}" --train-mode grpo --batch-size "${BATCH_SIZE}" --grpo-sde-steps "${SDE_STEPS}" --grpo-eta "${ETA}" \
    --grpo-beta "${BETA}" ${shared[@]+"${shared[@]}"} --grpo-anchor-weights ${ANCHOR_WEIGHTS} \
    --grpo-progress-weight "${PROGRESS_WEIGHT}" --grpo-adv-eps "${ADV_EPS}" ${options[@]+"${options[@]}"} \
    --grpo-export-interval "${EXPORT_INTERVAL}" --metric-cache-path "${METRIC_CACHE}" --pdm-workers "${PDM_WORKERS}" \
    "${start[@]}" 2>&1 | stamp | tee -a "${RUN_ROOT}/train.log"
fi
echo "done: ${RUN_ROOT} (run.log, train.log); evaluate with: NUM_CANDIDATES=1 bash scripts/eval/run_planning_eval.sh <checkpoint>"

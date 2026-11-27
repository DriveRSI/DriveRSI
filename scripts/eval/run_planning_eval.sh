#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT=${1:?usage: run_planning_eval.sh <checkpoint>}
CODE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPENSCENE_DATA_ROOT=${OPENSCENE_DATA_ROOT:?set OPENSCENE_DATA_ROOT to the NAVSIM (OpenScene) data root}
DRIVERSI_DATA=${DRIVERSI_DATA:-${CODE_ROOT}/data}
DRIVERSI_RUNS=${DRIVERSI_RUNS:-${CODE_ROOT}/runs}
EVAL_DATA=${EVAL_DATA:-${DRIVERSI_DATA}/navsim_navtest}
EVAL_METRIC_CACHE=${EVAL_METRIC_CACHE:-${DRIVERSI_DATA}/metric_cache_navtest}
NUM_CANDIDATES=${NUM_CANDIDATES:-1 8}
SEED=${SEED:-0}
CANDIDATE_SAMPLER=${CANDIDATE_SAMPLER:-sde}
CANDIDATE_ETA=${CANDIDATE_ETA:-0.5}
CANDIDATE_SDE_STEPS=${CANDIDATE_SDE_STEPS:-7}
PDM_ALL=${PDM_ALL:-0}
EVALUATOR_FUTURE=${EVALUATOR_FUTURE:-generated}
[[ "${EVALUATOR_FUTURE}" == generated || "${EVALUATOR_FUTURE}" == noise ]] || { echo "EVALUATOR_FUTURE: generated or noise" >&2; exit 2; }
OUT_DIR=${OUT_DIR:-${DRIVERSI_RUNS}/eval/$(basename "$(dirname "${CHECKPOINT}")")_$(basename "${CHECKPOINT}" .pt)}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
for path in "${CHECKPOINT}" "${EVAL_DATA}" "${EVAL_METRIC_CACHE}/metadata"; do
  [[ -e "${path}" ]] || { echo "missing: ${path}" >&2; exit 2; }
done

export OPENSCENE_DATA_ROOT
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}
export NUPLAN_MAP_VERSION=${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

cd "${CODE_ROOT}"
mkdir -p "${OUT_DIR}"
exec > >(tee -a "${OUT_DIR}/run.log") 2>&1
echo "planning eval of ${CHECKPOINT}: N in ${NUM_CANDIDATES}, seed ${SEED}, candidates ${CANDIDATE_SAMPLER}," \
  "PDM of all candidates ${PDM_ALL}, SDE eta ${CANDIDATE_ETA} on the last ${CANDIDATE_SDE_STEPS} steps,"
echo "  ${EVAL_DATA} + ${EVAL_METRIC_CACHE}; outputs ${OUT_DIR}"
if [[ "${EVALUATOR_FUTURE}" == noise ]]; then echo "  N > 1: the evaluator reads noise in place of every candidate's future"; fi

stamp() { while IFS= read -r line; do printf '%(%F %T)T %s\n' -1 "${line}"; done; }

for n in ${NUM_CANDIDATES}; do
  tag=""
  if [[ ${n} != 1 && "${CANDIDATE_SAMPLER}" == sde ]]; then tag="_sde"; fi
  future_tag=""
  if [[ ${n} != 1 && "${EVALUATOR_FUTURE}" == noise ]]; then future_tag="_noisefuture"; fi
  output=${OUT_DIR}/n${n}${tag}${future_tag}_seed${SEED}.jsonl
  if [[ -f "${output}" ]]; then
    echo "rollout finished, skipping: ${output}"
    continue
  fi
  if [[ ${n} == 1 ]]; then mode_flags=(--mode wam); else mode_flags=(--mode vm --num-candidates "${n}" --candidate-sampler "${CANDIDATE_SAMPLER}"); fi
  if [[ -n "${tag}" ]]; then
    mode_flags+=(--candidate-eta "${CANDIDATE_ETA}" --candidate-sde-steps "${CANDIDATE_SDE_STEPS}")
  fi
  if [[ ${n} != 1 && "${PDM_ALL}" == 1 ]]; then mode_flags+=(--pdm-all-candidates); fi
  if [[ -n "${future_tag}" ]]; then mode_flags+=(--evaluator-future noise); fi
  python -m src.navsim.eval "${mode_flags[@]}" --dataset-path "${EVAL_DATA}" --checkpoint "${CHECKPOINT}" \
    --metric-cache-path "${EVAL_METRIC_CACHE}" --output "${output}" --num-gpus "${NPROC_PER_NODE}" --seed "${SEED}" \
    2>&1 | stamp | tee -a "${OUT_DIR}/eval.log"
done

python - "${OUT_DIR}" 2>&1 <<'PY' | tee "${OUT_DIR}/summary.txt"
import json
import sys
from pathlib import Path

import numpy as np

for path in sorted(Path(sys.argv[1]).glob("n*_seed*.jsonl"), key=lambda p: (int(p.name[1:].split("_")[0]), p.name)):
    records = [json.loads(line) for line in path.open(encoding="utf-8")]
    line = f"{path.name}: scenes {len(records)}, PDMS {np.mean([r['pdm_score'] for r in records]):.6f}"
    if "candidates" in records[0]:
        utility = np.array([r["candidates"]["utility"] for r in records])
        chosen = np.array([r["candidates"]["chosen"] for r in records])
        ends = np.array([[trajectory[-1][:2] for trajectory in r["candidates"]["trajectory"]] for r in records])
        spread = np.linalg.norm(ends - ends.mean(1, keepdims=True), axis=-1).mean()
        line += (f" | utility max - min {np.mean(utility.max(1) - utility.min(1)):.4f},"
                 f" picks other than candidate 0 {np.mean(chosen != 0):.1%}, endpoint spread {spread:.2f} m")
        if "pdm_score" in records[0]["candidates"]:
            pdms = np.array([r["candidates"]["pdm_score"] for r in records])
            line += (f" | oracle@{pdms.shape[1]} {pdms.max(1).mean():.6f}, candidate 0 {pdms[:, 0].mean():.6f},"
                     f" candidates' mean {pdms.mean():.6f}")
    print(line)
PY
echo "done: ${OUT_DIR} (run.log, eval.log, summary.txt)"

#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-loop}
CODE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DRIVERSI_DATA=${DRIVERSI_DATA:-${CODE_ROOT}/data}
DRIVERSI_RUNS=${DRIVERSI_RUNS:-${CODE_ROOT}/runs}
START=${START:?set START to the starting checkpoint of the loop}
START_N8=${START_N8:-none}
RUN_ROOT=${RUN_ROOT:-${DRIVERSI_RUNS}/loop/${RUN}}
PARTS=${PARTS:-${DRIVERSI_DATA}/navsim_navtrain_part}
METRIC_CACHE=${METRIC_CACHE:-${DRIVERSI_DATA}/metric_cache_navtrain}
ROUNDS=${ROUNDS:-3}
NPROC_PER_NODE=${NPROC_PER_NODE:-4}
BATCH_SIZE=${BATCH_SIZE:-2}
ETA=${ETA:-0.3}
SDE_STEPS=${SDE_STEPS:-7}
BETA=${BETA:-100}
MIN_UPDATES=${MIN_UPDATES:-2000}
MAX_UPDATES=${MAX_UPDATES:-4000}
SAVE_INTERVAL=500
BIG_TEST_STAGGER=${BIG_TEST_STAGGER:-120}
if [[ ! -e "${PARTS}0" || ! -e "${PARTS}1" || ! -e "${PARTS}2" || ! -e "${PARTS}3" ]]; then
  [[ -e "${DRIVERSI_DATA}/navsim_navtrain" ]] || { echo "missing: ${DRIVERSI_DATA}/navsim_navtrain" >&2; exit 2; }
  python "${CODE_ROOT}/scripts/split_parts.py" "${DRIVERSI_DATA}/navsim_navtrain" 4 "${PARTS}"
fi
for path in "${START}" "${METRIC_CACHE}/metadata" "${PARTS}"{0,1,2,3} "${DRIVERSI_DATA}/navsim_navtest" "${DRIVERSI_DATA}/metric_cache_navtest/metadata"; do
  [[ -e "${path}" ]] || { echo "missing: ${path}" >&2; exit 2; }
done

export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/src:${PYTHONPATH:-}"
cd "${CODE_ROOT}"
mkdir -p "${RUN_ROOT}"
exec > >(tee -a "${RUN_ROOT}/loop.log") 2>&1
echo "loop ${RUN}: from ${START}, ${ROUNDS} rounds on ${PARTS}{0..3};" \
  "probe and GRPO at eta ${ETA} on the last ${SDE_STEPS} steps, beta ${BETA}, ${NPROC_PER_NODE} GPUs x ${BATCH_SIZE} scenes," \
  "${MIN_UPDATES} ... ${MAX_UPDATES} updates per round; outputs ${RUN_ROOT}"

failure_set() { python "${CODE_ROOT}/scripts/grpo/failure_set.py" "$@"; }

big_test_parts() {
  local policy=$1 probe=$2 p
  shift 2
  for p in "$@"; do
    NPROC_PER_NODE=${NPROC_PER_NODE} NUM_CANDIDATES=8 CANDIDATE_SAMPLER=sde CANDIDATE_ETA=${ETA} CANDIDATE_SDE_STEPS=${SDE_STEPS} \
      PDM_ALL=1 EVAL_DATA=${PARTS}${p} EVAL_METRIC_CACHE=${METRIC_CACHE} OUT_DIR=${probe}/part${p} \
      bash scripts/eval/run_planning_eval.sh "${policy}" || return 1
  done
}

navtest_n8() {
  NPROC_PER_NODE=${NPROC_PER_NODE} NUM_CANDIDATES=8 CANDIDATE_SAMPLER=sde CANDIDATE_ETA=0.5 CANDIDATE_SDE_STEPS=7 PDM_ALL=1 \
    OUT_DIR=$2 bash scripts/eval/run_planning_eval.sh "$1"
}

if [[ ! -f "${START_N8}" ]]; then
  START_N8=${RUN_ROOT}/round0/navtest/n8_sde_seed0.jsonl
  navtest_n8 "${START}" "${RUN_ROOT}/round0/navtest"
fi
summary() { failure_set summary --run-root "${RUN_ROOT}" --start "${START}" --start-n8 "${START_N8}" > "${RUN_ROOT}/summary.txt"; }

policy=${START}
for ((r = 1; r <= ROUNDS; r++)); do
  R=${RUN_ROOT}/round${r}
  echo "== round ${r}: probe of ${policy}"
  big_test_parts "${policy}" "${R}/probe" 0 2 & first=$!
  { sleep "${BIG_TEST_STAGGER}"; big_test_parts "${policy}" "${R}/probe" 1 3; } & second=$!
  failed=0
  wait "${first}" || failed=1
  wait "${second}" || failed=1
  (( failed == 0 )) || { echo "round ${r}: probe failed" >&2; exit 1; }

  previous=()
  if (( r > 1 )); then previous=(--previous "${RUN_ROOT}/round$((r - 1))/failure_set.json"); fi
  built=$(failure_set build --round "${r}" --policy "${policy}" --probe "${R}/probe" --parts "${PARTS}"{0,1,2,3} --eta "${ETA}" \
    --sde-steps "${SDE_STEPS}" --out "${R}" --scenes-per-update $((NPROC_PER_NODE * BATCH_SIZE)) --round-to "${SAVE_INTERVAL}" \
    --min-updates "${MIN_UPDATES}" --max-updates "${MAX_UPDATES}" ${previous[@]+"${previous[@]}"})
  echo "${built}"
  summary
  updates=${built##*updates }
  if (( updates == 0 )); then
    echo "round ${r}: stopping, the failure set is too small"
    break
  fi

  read -r anchor resume best < <(failure_set anchor --run-root "${RUN_ROOT}" --round "${r}" --start "${START}" --start-n8 "${START_N8}")
  steps=${updates}
  if [[ "${resume}" != - ]]; then
    mkdir -p "${R}/grpo"
    [[ -e "${R}/grpo/$(basename "${resume}")" ]] || ln -s "${resume}" "${R}/grpo/$(basename "${resume}")"
    done_steps=${resume##*_step_}
    steps=$((${done_steps%.pt} + updates))
  fi
  echo "== round ${r}: GRPO to update ${steps} on ${R}/failure_set, anchor ${anchor} (navtest N=8 ${best})" \
    "$([[ "${resume}" != - ]] && echo "continuing ${resume}" || echo "new adapters")"
  INIT=${anchor} RUN=${RUN}_round${r} RUN_ROOT=${R}/grpo TRAIN_DATA=${R}/failure_set METRIC_CACHE=${METRIC_CACHE} STEPS=${steps} \
    SAVE_INTERVAL=${SAVE_INTERVAL} EXPORT_INTERVAL=${steps} SDE_STEPS=${SDE_STEPS} ETA=${ETA} BETA=${BETA} SHARED_NOISE=1 \
    ANCHOR_WEIGHTS="1 1 1" PROGRESS_WEIGHT=10 ADV_EPS=0.02 NPROC_PER_NODE=${NPROC_PER_NODE} BATCH_SIZE=${BATCH_SIZE} \
    bash scripts/grpo/run_grpo.sh
  policy=${R}/grpo/grpo.pt

  echo "== round ${r}: navtest N=8 of ${policy}"
  navtest_n8 "${policy}" "${R}/navtest"
  summary
done
summary
cat "${RUN_ROOT}/summary.txt"
echo "done: ${RUN_ROOT} (loop.log, summary.txt)"

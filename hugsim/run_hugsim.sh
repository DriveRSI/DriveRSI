#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CHECKPOINT=${CHECKPOINT:?set CHECKPOINT to a DriveRSI checkpoint}
AGENT=${AGENT:-driversi}
POLICY=(--ego-inputs acc0)
SET=${SET:-prechallenge345}
GPUS=${GPUS:-0 1 2 3 4 5 6 7}
SLOTS=${SLOTS:-2}
BENCH_ARGS=${BENCH_ARGS:-}
SIM_ARGS=${SIM_ARGS:-}
HUGSIM_GARAGE=${HUGSIM_GARAGE:?set HUGSIM_GARAGE to a HUGSIM_garage checkout}
HUGSIM_PYTHON=${HUGSIM_PYTHON:-${HUGSIM_GARAGE}/.pixi/envs/default/bin/python}
export HUGSIM_DATA=${HUGSIM_DATA:?set HUGSIM_DATA to the HUGSIM benchmark data}
export HUGSIM_OUT=${HUGSIM_OUT:-${DRIVERSI_RUNS:-${CODE_ROOT}/runs}/hugsim}
export NUSCENES_RAW=${NUSCENES_RAW:-${HUGSIM_DATA}/nuscenes_raw}
SOCKETS=${SOCKETS:-/tmp/driversi_hugsim/${AGENT}}
for path in "${CHECKPOINT}" "${HUGSIM_GARAGE}/run_benchmark.py" "${HUGSIM_PYTHON}" "${HUGSIM_DATA}/HUGSIM/ss/scenarios/${SET}"; do
  [[ -e "${path}" ]] || { echo "missing: ${path}" >&2; exit 2; }
done
mkdir -p ~/.unified_data_cache
[[ -e ~/.unified_data_cache/nusc_trainval ]] || ln -sfn "${HUGSIM_DATA}/HUGSIM/nusc_map_cache/nusc_trainval" ~/.unified_data_cache/nusc_trainval

mkdir -p "${SOCKETS}"
exec 9> "${SOCKETS}.lock"
flock -n 9 || { echo "another run of ${AGENT} holds ${SOCKETS}.lock" >&2; exit 2; }
rm -f "${SOCKETS}"/gpu*_slot*.sock
export HUGSIM_GARAGE DRIVERSI_HUGSIM_AGENT=${AGENT} DRIVERSI_HUGSIM_SOCKETS=${SOCKETS}
export "HUGSIM_AD_${AGENT^^}=${CODE_ROOT}/hugsim/launch.sh"
LOG_DIR=${HUGSIM_OUT}/${SET}/logs_${AGENT}
mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_DIR}/run.log") 2>&1
echo "hugsim ${AGENT}: ${CHECKPOINT} ${POLICY[*]}"
echo "  set ${SET}, GPUs ${GPUS} x ${SLOTS} servers, episodes in ${HUGSIM_OUT}/${SET}/<dataset>_${AGENT}"

SERVER_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID "PYTHONPATH=${CODE_ROOT}:${CODE_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
  TOKENIZERS_PARALLELISM=false "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}")
pids=() logs=() bench=
stop() {
  local running=(${bench:+"${bench}"} ${pids[@]+"${pids[@]}"})
  if (( ${#running[@]} )); then
    kill "${running[@]}" 2>/dev/null || true
    wait "${running[@]}" 2>/dev/null || true
  fi
}
trap stop EXIT
cd "${CODE_ROOT}"
for gpu in ${GPUS}; do
  for ((slot = 0; slot < SLOTS; slot++)); do
    log=${LOG_DIR}/server_gpu${gpu}_slot${slot}.log
    : > "${log}"
    env "${SERVER_ENV[@]}" CUDA_VISIBLE_DEVICES="${gpu}" python -m hugsim.server --agent "${AGENT}" --checkpoint "${CHECKPOINT}" \
      "${POLICY[@]}" --sockets "${SOCKETS}" --slot "${slot}" > "${log}" 2>&1 &
    pids+=($!) logs+=("${log}")
  done
done
alive() { for pid in "${pids[@]}"; do kill -0 "${pid}" 2>/dev/null || return 1; done; }
for log in "${logs[@]}"; do
  until grep -q " ready on " "${log}"; do
    alive || { echo "a model server exited before it was ready; see ${LOG_DIR}/server_*.log" >&2; exit 1; }
    sleep 10
  done
done
echo "${#pids[@]} model servers ready"

cd "${HUGSIM_GARAGE}"
slots=()
for gpu in ${GPUS}; do slots+=("${gpu}:${SLOTS}"); done
"${HUGSIM_PYTHON}" run_benchmark.py --agents "${AGENT}" --set "${SET}" --slots "${slots[@]}" \
  ${BENCH_ARGS} -- --before_fixes --obs_channels rgb ${SIM_ARGS} &
bench=$!
wait "${bench}"
bench=
alive || echo "WARNING: a model server died during the run (${LOG_DIR}/server_*.log): its episodes have no record; re-run to finish them"

"${HUGSIM_PYTHON}" get_score.py "${SET}" "${AGENT}" | tee "${HUGSIM_OUT}/${SET}/score_${AGENT}.txt"
"${HUGSIM_PYTHON}" aggregate_benchmark.py --agents "${AGENT}" --set "${SET}" | tee "${HUGSIM_OUT}/${SET}/aggregate_${AGENT}.txt"
crashed=$(find "${HUGSIM_OUT}/${SET}" -path "*_${AGENT}/*/agent_crash.txt" 2>/dev/null | wc -l)
echo "episodes with agent_crash.txt: ${crashed}"
find "${HUGSIM_OUT}/${SET}" -path "*_${AGENT}/*/agent_crash.txt" 2>/dev/null | head -20

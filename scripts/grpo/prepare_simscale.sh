#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPENSCENE_DATA_ROOT=${OPENSCENE_DATA_ROOT:?set OPENSCENE_DATA_ROOT to the NAVSIM (OpenScene) data root}
SIMSCALE_DATA=${SIMSCALE_DATA:?set SIMSCALE_DATA to the SimScale data (synthetic_reaction_pdm_v1.0-<r>/)}
SIMSCALE=${SIMSCALE:?set SIMSCALE to the output folder (r<r>_part<p>, cache_r<r>)}
WORKERS=${WORKERS:-64}
CACHE_WORKER=${CACHE_WORKER:-worker=ray_distributed_no_torch worker.threads_per_node=80 gpu=false}
(( $# > 0 )) || { echo "usage: prepare_simscale.sh <round> ..." >&2; exit 2; }

export OPENSCENE_DATA_ROOT
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}
export NUPLAN_MAP_VERSION=${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}
export NAVSIM_EXP_ROOT=${NAVSIM_EXP_ROOT:-${SIMSCALE}}
export PYTHONPATH="${CODE_ROOT}:${CODE_ROOT}/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
FILTER=navsim/planning/script/config/common/train_test_split/scene_filter/simscale_pdm.yaml

cd "${CODE_ROOT}"
for r in "$@"; do
  clips=${SIMSCALE_DATA}/synthetic_reaction_pdm_v1.0-${r}
  [[ -d "${clips}/meta_datas" && -d "${clips}/sensor_blobs" ]] || { echo "missing: ${clips}/{meta_datas,sensor_blobs}" >&2; exit 2; }
  python scripts/split_parts.py "${clips}/meta_datas" 6 "${SIMSCALE}/meta/r${r}_part" --pattern '*'
  for p in 0 1 2 3 4 5; do
    out=${SIMSCALE}/r${r}_part${p}
    if [[ -f "${out}/metadata.txt" ]]; then echo "round ${r} part ${p} done, skipping"; continue; fi
    python -m src.navsim.process_data --navsim-log-path "${SIMSCALE}/meta/r${r}_part${p}" --sensor-blobs-path "${clips}/sensor_blobs" \
      --output-path "${out}" --scene-filter-config "${FILTER}" --image-paths --num-workers "${WORKERS}"
  done
  cache=${SIMSCALE}/cache_r${r}
  if ls "${cache}"/metadata/*.csv > /dev/null 2>&1; then echo "round ${r} cache done, skipping"; continue; fi
  python -m navsim.planning.script.run_metric_caching train_test_split=simscale_pdm ${CACHE_WORKER} \
    navsim_log_path="${clips}/meta_datas" metric_cache_path="${cache}" metric_cache_type=pdm_simscale
done

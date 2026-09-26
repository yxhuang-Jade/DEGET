set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_NAME="${DATASET_NAME:-${DATASET:-Beauty}}"
GPU_ID="${GPU_ID:-0}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
DATA_DIR_ROOT="${DATA_DIR:-${PROJECT_ROOT}/data/AmazonReviews2014}"
if [[ "${DATA_DIR_ROOT}" != /* ]]; then
  DATA_DIR_ROOT="${PROJECT_ROOT}/${DATA_DIR_ROOT}"
fi
export DATA_DIR="${DATA_DIR_ROOT}"
case "${DATASET_NAME}" in
  Beauty|Sports|Toys) ;;
  *) echo "[ERROR] DATASET_NAME must be Beauty, Sports, or Toys: ${DATASET_NAME}" >&2; exit 1 ;;
esac
if [[ -n "${DATASET:-}" && "${DATASET}" != "${DATASET_NAME}" ]]; then
  echo "[ERROR] DATASET and DATASET_NAME disagree" >&2; exit 1
fi
export DATASET="${DATASET_NAME}"
SEED="${SEED:-2024}"
case "${SEED}" in
  ''|*[!0-9]*) echo "[ERROR] SEED must be a non-negative integer: ${SEED}" >&2; exit 1 ;;
esac
DATASET_DIR="${DATA_DIR_ROOT}/${DATASET_NAME}"
ITEM_FILE="${DATASET_DIR}/${DATASET_NAME}.item.json"
DEGET_PROJECT="DEGET"
DEGET_SEM_DIR="${PROJECT_ROOT}/artifacts/${DEGET_PROJECT}/seed2024/${DATASET_NAME}/DE-stage"
DEGET_SEM_CKPT="${DEGET_SEM_DIR}/best.pth"
DEGET_SID_ROOT="${DEGET_SID_ROOT:-${PROJECT_ROOT}/sid_cache_deget}"
TIGER_SID_ROOT="${PROJECT_ROOT}/sid_cache_tiger"
DEGET_S1EMB="${PROJECT_ROOT}/artifacts/${DEGET_PROJECT}/seed2024/${DATASET_NAME}/s1emb_item_vectors.npy"
resolve_deget_sid(){ python "${PROJECT_ROOT}/tools/resolve_sid.py" --cache_root "${DEGET_SID_ROOT}" --dataset "${DATASET_NAME}"; }
resolve_tiger_sid(){ python "${PROJECT_ROOT}/tools/resolve_sid.py" --cache_root "${TIGER_SID_ROOT}" --dataset "${DATASET_NAME}"; }


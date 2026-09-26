set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
DATASET_NAME="${DATASET_NAME:-${DATASET:-Beauty}}"
GPU_ID="${GPU_ID:-0}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

SHARE_PATHS="${ROOT}/paths_DEGET.sh"
SHARE_TRAIN="${ROOT}/train_DEGET.py"
SHARE_TEST="${ROOT}/test_DEGET.py"
SHARE_MODEL="${ROOT}/shared_embedding_model.py"
for f in "${SHARE_PATHS}" "${SHARE_TRAIN}" "${SHARE_TEST}" "${SHARE_MODEL}"; do
  test -f "$f" || { echo "[DEGET][ERROR] required main-share file missing: $f" >&2; exit 1; }
done
source "${SHARE_PATHS}"

CONFIG="${HERE}/config_DEGET.yaml"
DATASET_DIR="${DATA_DIR_ROOT}/${DATASET_NAME}"
ITEM_FILE="${DATASET_DIR}/${DATASET_NAME}.item.json"

STAGE1_DIR="${DEGET_SEM_DIR}"
STAGE1_CKPT="${DEGET_SEM_CKPT}"

DEGET_SID_ROOT="${DEGET_SID_ROOT:-${PROJECT_ROOT}/sid_cache_deget}"
DEGET_S1EMB="${PROJECT_ROOT}/artifacts/DEGET/seed2024/${DATASET_NAME}/s1emb_item_vectors.npy"
PROJECT_NAME="DEGET"
RQ_CHECKPOINT_SELECTION="${RQ_CHECKPOINT_SELECTION:-best_collision}"
case "${RQ_CHECKPOINT_SELECTION}" in
  best_collision|best_usage_then_collision) ;;
  *) echo "[ERROR] RQ_CHECKPOINT_SELECTION must be best_collision or best_usage_then_collision" >&2; exit 1 ;;
esac
STAGE2_LR="${STAGE2_LR:-0.003}"
STAGE4_LR="${STAGE4_LR:-0.0003}"

resolve_deget_sid(){ python "${PROJECT_ROOT}/tools/resolve_sid.py" --cache_root "${DEGET_SID_ROOT}" --dataset "${DATASET_NAME}"; }
seed_base(){
  local seed="$1"
  case "${seed}" in
    2024|2025|2026) ;;
    *) echo "[ERROR] SEED must be 2024, 2025, or 2026: ${seed}" >&2; return 1 ;;
  esac
  echo "${PROJECT_NAME}/seed${seed}/${DATASET_NAME}"
}

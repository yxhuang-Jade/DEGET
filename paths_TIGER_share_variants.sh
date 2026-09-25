set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/paths.sh"

TIGER_SHARE_PROJECT="DEGET_TIGER_share"
TIGER_SHARE_HIS50_PROJECT="DEGET_TIGER_share_his50"
TIGER_0003_SHARE_PROJECT="TIGER"
TIGER_0003_SHARE_HIS50_PROJECT="TIGER_his50"

TIGER_DEGET_SHARE_PROJECT="DEGET_share"
TIGER_DEGET_SHARE_HIS50_PROJECT="DEGET_share_his50"

variant_paths() {
  local project="$1"
  VARIANT_BASE_CKPT="${PROJECT_ROOT}/ckpt/${project}/seed${SEED}/${DATASET_NAME}"
  VARIANT_BASE_LOG="${PROJECT_ROOT}/log/${project}/seed${SEED}/${DATASET_NAME}"
  VARIANT_BASE_RESULTS="${PROJECT_ROOT}/results/${project}/seed${SEED}/${DATASET_NAME}"
  VARIANT_BASE_TB="${PROJECT_ROOT}/tensorboard/${project}/seed${SEED}/${DATASET_NAME}"
}

TIGER_DEGET_SHARE_HIS50_SEM_DIR="${PROJECT_ROOT}/artifacts/${TIGER_DEGET_SHARE_HIS50_PROJECT}/${DATASET_NAME}/semantic_encoder"
TIGER_DEGET_SHARE_HIS50_SEM_CKPT="${TIGER_DEGET_SHARE_HIS50_SEM_DIR}/best.pth"
TIGER_DEGET_SHARE_HIS50_SID_ROOT="${PROJECT_ROOT}/sid_cache_deget_share_his50"
TIGER_DEGET_SHARE_HIS50_S1EMB="${PROJECT_ROOT}/artifacts/${TIGER_DEGET_SHARE_HIS50_PROJECT}/${DATASET_NAME}/s1emb_item_vectors.npy"
resolve_tiger_degetsid_share_his50_sid() {
  python "${PROJECT_ROOT}/tools/resolve_sid.py" --cache_root "${TIGER_DEGET_SHARE_HIS50_SID_ROOT}" --dataset "${DATASET_NAME}"
}

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/paths.sh"

TIGER_0003_SHARE_PROJECT="TIGER"

variant_paths() {
  local project="$1"
  VARIANT_BASE_CKPT="${PROJECT_ROOT}/ckpt/${project}/seed${SEED}/${DATASET_NAME}"
  VARIANT_BASE_LOG="${PROJECT_ROOT}/log/${project}/seed${SEED}/${DATASET_NAME}"
  VARIANT_BASE_RESULTS="${PROJECT_ROOT}/results/${project}/seed${SEED}/${DATASET_NAME}"
  VARIANT_BASE_TB="${PROJECT_ROOT}/tensorboard/${project}/seed${SEED}/${DATASET_NAME}"
}


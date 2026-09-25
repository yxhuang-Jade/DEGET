set -euo pipefail
SEED="${1:-${SEED:-2024}}"
export SEED
ROOT="$(cd "$(dirname "$0")" && pwd)"; cd "${ROOT}"; source "${ROOT}/paths_TIGER_share_variants.sh"
mkdir -p "${PROJECT_ROOT}/ckpt/${TIGER_0003_SHARE_PROJECT}/seed${SEED}/${DATASET_NAME}"
exec 8>"${PROJECT_ROOT}/ckpt/${TIGER_0003_SHARE_PROJECT}/seed${SEED}/${DATASET_NAME}/.pipeline.lock"
flock 8
echo "[TIGER_0-003_share] data(reuse) -> TIGER SID(reuse) -> generator lr=0.003 hard shared history20"
CONFIG_FILE=config_TIGER.yaml bash data_DEGET.sh
bash sid_TIGER.sh
bash stage3_TIGER_0-003_share.sh
bash test3_TIGER_0-003_share.sh

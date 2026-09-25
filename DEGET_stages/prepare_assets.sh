set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/common.sh"
cd "${PROJECT_ROOT}"

CONFIG_FILE="${CONFIG}" bash "${PROJECT_ROOT}/data_DEGET.sh"
bash "${PROJECT_ROOT}/DE_stage.sh"
test -s "${STAGE1_CKPT}" || { echo "[ERROR] Missing DE-stage checkpoint: ${STAGE1_CKPT}" >&2; exit 1; }
bash "${HERE}/build_deget_sid.sh"

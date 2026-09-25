set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SEED="${1:?usage: run_seed.sh SEED}"
export SEED
source "${HERE}/common.sh"
BASE="$(seed_base "${SEED}")"
mkdir -p "${PROJECT_ROOT}/ckpt/${BASE}"
exec 8>"${PROJECT_ROOT}/ckpt/${BASE}/.pipeline.lock"
flock 8
if [[ "${DEGET_ASSETS_READY:-false}" != "true" ]]; then
  bash "${HERE}/prepare_assets.sh"
fi
echo "============================================================"
echo "[DEGET] dataset=${DATASET_NAME} seed=${SEED} gpu=${GPU_ID}"
echo "[DEGET] DE-stage=shared seed2024 (lr=0.003; trained automatically when missing)"
echo "[DEGET] GE-stage lr=${STAGE2_LR}"
echo "[DEGET] T-stage lr=${STAGE4_LR}"
echo "============================================================"
bash "${HERE}/GE_stage_seed.sh" "${SEED}"
bash "${HERE}/test_GE_seed.sh" "${SEED}"
bash "${HERE}/T_stage_seed.sh" "${SEED}"
bash "${HERE}/test_T_seed.sh" "${SEED}"

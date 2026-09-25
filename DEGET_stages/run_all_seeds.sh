set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/common.sh"

echo "[DEGET] dataset=${DATASET_NAME} gpu=${GPU_ID}"
echo "[DEGET] DE-stage seed2024 -> DEGET -> GE-stage -> T-stage"
echo "[DEGET] GE-stage/T-stage seeds are SERIAL: 2024 -> 2025 -> 2026"

bash "${HERE}/prepare_assets.sh"
for SEED in 2024 2025 2026; do
  DEGET_ASSETS_READY=true bash "${HERE}/run_seed.sh" "${SEED}"
done

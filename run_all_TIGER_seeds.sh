set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "${ROOT}"

for SEED in 2024 2025 2026; do
  echo "[TIGER_0-003_share] dataset=${DATASET_NAME:-Beauty} seed=${SEED}"
  bash "${ROOT}/run_all_TIGER_0-003_share.sh" "${SEED}"
done

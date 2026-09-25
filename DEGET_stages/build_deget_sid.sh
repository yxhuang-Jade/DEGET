set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
cd "${PROJECT_ROOT}"

test -f "${STAGE1_CKPT}" || { echo "[DEGET][ERROR] missing reused DE-stage: ${STAGE1_CKPT}"; exit 1; }
test -f "${ITEM_FILE}" || { echo "[DEGET][ERROR] missing item file: ${ITEM_FILE}"; exit 1; }
mkdir -p "${DEGET_SID_ROOT}/${DATASET_NAME}"
exec 9>"${DEGET_SID_ROOT}/${DATASET_NAME}/.sid.lock"
flock 9
FORCE=()
[[ "${FORCE_SID_REBUILD:-false}" == "true" ]] && FORCE=(--force)

echo "[DEGET][SID] dataset=${DATASET_NAME} gpu=${GPU_ID}"
echo "[DEGET][SID] DE-stage=REUSE only: ${STAGE1_CKPT}"
echo "[DEGET][SID] PCA128 -> frozen DE-stage MLP (=RQ encoder) -> RQ -> trainable mirrored decoder"
echo "[DEGET][SID] RQ-VAE lr=0.001; DE-stage MLP frozen"
python "${HERE}/prepare_deget_sid.py" \
  --config_file="${CONFIG}" \
  --dataset="${DATASET_NAME}" \
  --data_dir="${DATASET_DIR}" \
  --stage1_checkpoint="${STAGE1_CKPT}" \
  --sid_cache_dir="${DEGET_SID_ROOT}" \
  --rqvae_checkpoint_selection="${RQ_CHECKPOINT_SELECTION}" \
  "${FORCE[@]}"

SID_FILE="$(resolve_deget_sid)"
echo "[DEGET][SID] active=${SID_FILE}"
python "${PROJECT_ROOT}/tools/export_s1emb.py" \
  --sid_file="${SID_FILE}" \
  --item_file="${ITEM_FILE}" \
  --output="${DEGET_S1EMB}" \
  --dim=128

echo "[DEGET][S1Emb] ${DEGET_S1EMB}"
if [[ -n "${TIGER_DEGET_U_SHARE_S1EMB:-}" && -f "${TIGER_DEGET_U_SHARE_S1EMB}" ]]; then
  python "${HERE}/compare_s1emb.py" --new "${DEGET_S1EMB}" --reference "${TIGER_DEGET_U_SHARE_S1EMB}"
fi

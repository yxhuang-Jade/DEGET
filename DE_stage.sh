set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/paths.sh"
cd "${PROJECT_ROOT}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${DEGET_SEM_DIR}"
FORCE_STAGE1_RETRAIN="${FORCE_STAGE1_RETRAIN:-false}"
STAGE1_LOCK="${DEGET_SEM_DIR}/.DE_stage.lock"

reuse_stage1_if_ready() {
    if [[ -s "${DEGET_SEM_CKPT}" && "${FORCE_STAGE1_RETRAIN}" != "true" ]]; then
        echo "[DEGET][DE-stage][REUSED] dataset=${DATASET_NAME} checkpoint=${DEGET_SEM_CKPT}"
        return 0
    fi
    return 1
}

if reuse_stage1_if_ready; then
    exit 0
fi

exec 9>"${STAGE1_LOCK}"
if command -v flock >/dev/null 2>&1; then
    flock 9
fi

if reuse_stage1_if_ready; then
    exit 0
fi

if [[ "${FORCE_STAGE1_RETRAIN}" == "true" ]]; then
    echo "[DEGET][DE-stage][FORCE-RETRAIN] dataset=${DATASET_NAME} checkpoint=${DEGET_SEM_CKPT}"
else
    echo "[DEGET][DE-stage][BUILD] dataset=${DATASET_NAME} checkpoint=${DEGET_SEM_CKPT}"
fi

python tools/check_sentence_model.py --config_file=config_DE.yaml

python pretrain_semantic_encoder.py \
  --config_file=config_DE.yaml --n_user_tokens=1 --user_token_mode=hash \
  --dataset="${DATASET_NAME}" --rand_seed=2024 --tokenizer_seed=2024 \
  --data_dir="${DATA_DIR_ROOT}" \
  --separate_dataset_outputs=false \
  --semantic_encoder_pretrain_dir="${DEGET_SEM_DIR}" \
  --semantic_encoder_checkpoint="${DEGET_SEM_CKPT}" \
  --semantic_encoder_pretrain_epochs=200 \
  --semantic_encoder_pretrain_patience=10 \
  --semantic_encoder_pretrain_val_delay=0 \
  --semantic_encoder_pretrain_eval_interval=1

if [[ ! -s "${DEGET_SEM_CKPT}" ]]; then
    echo "[DEGET][DE-stage][ERROR] checkpoint was not created: ${DEGET_SEM_CKPT}" >&2
    exit 1
fi

echo "[DEGET][DE-stage][READY] checkpoint=${DEGET_SEM_CKPT}"

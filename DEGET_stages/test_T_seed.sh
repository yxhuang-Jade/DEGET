set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
SEED="${1:?usage: test_T_seed.sh SEED}"
SID_FILE="$(resolve_deget_sid)"
BASE="$(seed_base "${SEED}")"
CKPT="${PROJECT_ROOT}/ckpt/${BASE}/T-stage/best.pth"
cd "${PROJECT_ROOT}"
test -f "${CKPT}" || { echo "[DEGET][ERROR] missing T-stage best: ${CKPT}"; exit 1; }
python test_DEGET.py \
  --config_file="${CONFIG}" --n_user_tokens=1 --user_token_mode=hash \
  --ckpt_path="${CKPT}" --dataset="${DATASET_NAME}" --data_dir="${DATASET_DIR}" \
  --separate_dataset_outputs=false --model_name="${PROJECT_NAME}" --sid_file="${SID_FILE}" \
  --rand_seed="${SEED}" --tokenizer_seed=2024 \
  --rlp_train_stage=next_finetune \
  --results_dir="${PROJECT_ROOT}/results/${BASE}/test_T-stage" --log_dir="${PROJECT_ROOT}/log/${BASE}/test_T-stage" \
  --semantic_encoder_checkpoint="${STAGE1_CKPT}" --load_semantic_encoder_to_tiger=true \
  --use_semantic_encoder_inputs=false --freeze_t5_encoder=false --freeze_t5_decoder=false \
  --separate_encoder_decoder_embeddings=false --require_shared_sid_embeddings=true \
  --use_s1emb_ln_encoder_bridge=true --s1emb_item_embedding_file="${DEGET_S1EMB}"

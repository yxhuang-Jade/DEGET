set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
SEED="${1:?usage: GE_stage_seed.sh SEED}"
SID_FILE="$(resolve_deget_sid)"
BASE="$(seed_base "${SEED}")"
CKPT="${PROJECT_ROOT}/ckpt/${BASE}/GE-stage"
LOG="${PROJECT_ROOT}/log/${BASE}/GE-stage"
RES="${PROJECT_ROOT}/results/${BASE}/GE-stage"
TB="${PROJECT_ROOT}/tensorboard/${BASE}/GE-stage"
cd "${PROJECT_ROOT}"

echo "[DEGET][GE-stage] seed=${SEED} lr=${STAGE2_LR} SID=${SID_FILE}"
python train_DEGET.py \
  --config_file="${CONFIG}" --n_user_tokens=1 --user_token_mode=hash \
  --dataset="${DATASET_NAME}" --data_dir="${DATASET_DIR}" --separate_dataset_outputs=false \
  --model_name="${PROJECT_NAME}" --sid_file="${SID_FILE}" --sid_cache_dir="${DEGET_SID_ROOT}" \
  --rand_seed="${SEED}" --tokenizer_seed=2024 \
  --rlp_train_stage=semantic_decoder_pretrain \
  --ckpt_dir="${CKPT}" --log_dir="${LOG}" --results_dir="${RES}" --tensorboard_log_dir="${TB}" \
  --semantic_encoder_pretrain_dir="${STAGE1_DIR}" --semantic_encoder_checkpoint="${STAGE1_CKPT}" \
  --load_semantic_encoder_to_tiger=true --use_semantic_encoder_inputs=true \
  --freeze_t5_encoder=true --freeze_t5_decoder=false \
  --separate_encoder_decoder_embeddings=false --require_shared_sid_embeddings=true \
  --semantic_decoder_pretrain_epochs=200 --semantic_decoder_pretrain_patience=10 \
  --semantic_decoder_pretrain_val_delay=10 --semantic_decoder_pretrain_eval_interval=1 \
  --lr="${STAGE2_LR}"

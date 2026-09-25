set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
SEED="${1:?usage: T_stage_seed.sh SEED}"
SID_FILE="$(resolve_deget_sid)"
BASE="$(seed_base "${SEED}")"
STAGE2="${PROJECT_ROOT}/ckpt/${BASE}/GE-stage/best.pth"
CKPT="${PROJECT_ROOT}/ckpt/${BASE}/T-stage"
cd "${PROJECT_ROOT}"
test -f "${STAGE2}" || { echo "[DEGET][ERROR] missing GE-stage ${STAGE2}"; exit 1; }
test -f "${DEGET_S1EMB}" || { echo "[DEGET][ERROR] missing DE-stage item embeddings ${DEGET_S1EMB}"; exit 1; }

echo "[DEGET][T-stage] seed=${SEED} lr=${STAGE4_LR} init=${STAGE2}"
echo "[DEGET][T-stage] input=LN(SharedSIDEmb + fixed DE-stage-MLP(PCA128)); hard sharing=true"
python train_DEGET.py \
  --config_file="${CONFIG}" --n_user_tokens=1 --user_token_mode=hash \
  --dataset="${DATASET_NAME}" --data_dir="${DATASET_DIR}" --separate_dataset_outputs=false \
  --model_name="${PROJECT_NAME}" --sid_file="${SID_FILE}" --sid_cache_dir="${DEGET_SID_ROOT}" \
  --rand_seed="${SEED}" --tokenizer_seed=2024 \
  --rlp_train_stage=next_finetune \
  --ckpt_dir="${CKPT}" --log_dir="${PROJECT_ROOT}/log/${BASE}/T-stage" \
  --results_dir="${PROJECT_ROOT}/results/${BASE}/T-stage" --tensorboard_log_dir="${PROJECT_ROOT}/tensorboard/${BASE}/T-stage" \
  --init_checkpoint="${STAGE2}" \
  --semantic_encoder_pretrain_dir="${STAGE1_DIR}" --semantic_encoder_checkpoint="${STAGE1_CKPT}" \
  --load_semantic_encoder_to_tiger=true --use_semantic_encoder_inputs=false \
  --freeze_t5_encoder=false --freeze_t5_decoder=false \
  --separate_encoder_decoder_embeddings=false --require_shared_sid_embeddings=true \
  --use_s1emb_ln_encoder_bridge=true --s1emb_item_embedding_file="${DEGET_S1EMB}" \
  --epochs=200 --patience=15 --val_delay=0 --eval_interval=1 \
  --lr="${STAGE4_LR}" \
  --relation_multitask=false --stage2_keep_onehop_multitask=false \
  --relation_next_ratio=1.0 --relation_onehop_ratio=0.0 --lambda_onehop=0.0

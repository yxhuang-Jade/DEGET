set -euo pipefail
SEED="${1:-${SEED:-2024}}"
export SEED
source "$(cd "$(dirname "$0")" && pwd)/paths_TIGER_share_variants.sh"
cd "${PROJECT_ROOT}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PROJECT="${TIGER_0003_SHARE_PROJECT}"
variant_paths "${PROJECT}"
SID_FILE="$(resolve_tiger_sid)"
CKPT="${VARIANT_BASE_CKPT}/TIGER"
echo "[TIGER_0-003_share] dataset=${DATASET_NAME} history=20 SID=${SID_FILE} shared=True lr=0.003"
python train_DEGET.py \
  --config_file=config_TIGER.yaml --n_user_tokens=1 --user_token_mode=hash \
  --dataset="${DATASET_NAME}" --data_dir="${DATASET_DIR}" --separate_dataset_outputs=false \
  --max_item_seq_len=20 --model_name="${PROJECT}" --rand_seed="${SEED}" --tokenizer_seed=2024 --sid_file="${SID_FILE}" --sid_cache_dir="${TIGER_SID_ROOT}" \
  --rlp_train_stage=next_finetune --ckpt_dir="${CKPT}" \
  --log_dir="${VARIANT_BASE_LOG}/TIGER" \
  --results_dir="${VARIANT_BASE_RESULTS}/TIGER" \
  --tensorboard_log_dir="${VARIANT_BASE_TB}/TIGER" \
  --init_checkpoint=null --load_semantic_encoder_to_tiger=false --use_semantic_encoder_inputs=false \
  --freeze_t5_encoder=false --freeze_t5_decoder=false \
  --separate_encoder_decoder_embeddings=false --require_shared_sid_embeddings=true \
  --use_s1emb_ln_encoder_bridge=false --use_task_tokens=false \
  --epochs=200 --patience=25 --val_delay=50 --eval_interval=1 --lr=0.003 \
  --relation_multitask=false --relation_next_ratio=1.0 --relation_onehop_ratio=0.0 --lambda_onehop=0.0

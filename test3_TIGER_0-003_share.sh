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
CKPT="${VARIANT_BASE_CKPT}/TIGER/best.pth"
test -s "${CKPT}" || { echo "[TIGER_0-003_share][ERROR] missing checkpoint: ${CKPT}" >&2; exit 1; }
python test_DEGET.py \
  --config_file=config_TIGER.yaml --n_user_tokens=1 --user_token_mode=hash \
  --ckpt_path="${CKPT}" --dataset="${DATASET_NAME}" --data_dir="${DATASET_DIR}" \
  --separate_dataset_outputs=false --max_item_seq_len=20 --model_name="${PROJECT}" --rand_seed="${SEED}" --tokenizer_seed=2024 --sid_file="${SID_FILE}" \
  --rlp_train_stage=next_finetune --results_dir="${VARIANT_BASE_RESULTS}/test_TIGER" \
  --log_dir="${VARIANT_BASE_LOG}/test_TIGER" \
  --load_semantic_encoder_to_tiger=false --use_semantic_encoder_inputs=false \
  --freeze_t5_encoder=false --freeze_t5_decoder=false \
  --separate_encoder_decoder_embeddings=false --require_shared_sid_embeddings=true \
  --use_s1emb_ln_encoder_bridge=false --use_task_tokens=false

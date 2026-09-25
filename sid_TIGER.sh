set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/paths.sh"; cd "${PROJECT_ROOT}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p "${TIGER_SID_ROOT}/${DATASET_NAME}"
exec 9>"${TIGER_SID_ROOT}/${DATASET_NAME}/.sid.lock"
flock 9
if ! resolve_tiger_sid >/dev/null 2>&1; then
  python tools/check_sentence_model.py --config_file=config_TIGER.yaml
fi
FORCE_ARG=(); [[ "${FORCE_SID_REBUILD:-false}" == "true" ]] && FORCE_ARG=(--force)
python prepare_sids.py --config_file=config_TIGER.yaml --n_user_tokens=1 --user_token_mode=hash "${FORCE_ARG[@]}" --dataset="${DATASET_NAME}" --data_dir="${DATA_DIR_ROOT}" --separate_dataset_outputs=false --sid_cache_dir="${TIGER_SID_ROOT}" --use_semantic_mlp_for_sid=false --collision_assignment_mode=tiger_zero_based

set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/paths.sh"; cd "${PROJECT_ROOT}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
CONFIG_FILE="${CONFIG_FILE:-config_DE.yaml}"
mkdir -p "${DATASET_DIR}"
exec 7>"${DATASET_DIR}/.data.lock"
flock 7
python preprocess_2014.py --config_file="${CONFIG_FILE}" --dataset="${DATASET_NAME}" --data_dir="${DATA_DIR_ROOT}" --separate_dataset_outputs=false

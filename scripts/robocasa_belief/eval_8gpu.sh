#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COSMOS_REPO="${COSMOS_REPO:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-/mnt/share/codes/conda-envs/cosmos_policy_py310/bin/python}"
SIBLING_ROOT="$(cd "${COSMOS_REPO}/.." && pwd)"
ROBOCASA_REPO="${ROBOCASA_REPO:-${SIBLING_ROOT}/robocasa-cosmos-policy}"

POLICY_DIR="${POLICY_DIR:-/mnt/share/codes/kimi/hyt/checkpoints/nvidia/Cosmos-Policy-RoboCasa-Predict2-2B}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-/mnt/share/codes/kimi/hyt/checkpoints/nvidia/Cosmos-Predict2-2B-Video2World}"
CKPT_PATH="${CKPT_PATH:-${POLICY_DIR}/Cosmos-Policy-RoboCasa-Predict2-2B.pt}"
DATASET_STATS="${DATASET_STATS:-${POLICY_DIR}/robocasa_dataset_statistics.json}"
T5_EMBEDDINGS="${T5_EMBEDDINGS:-${POLICY_DIR}/robocasa_t5_embeddings.pkl}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${BASE_MODEL_DIR}/tokenizer/tokenizer.pth}"
CONFIG="${CONFIG:-cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference}"

TASK_NAME="${TASK_NAME:-TurnOffMicrowave}"
TRIALS_PER_TASK="${TRIALS_PER_TASK:-50}"
SEED="${SEED:-195}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
NUM_QUERIES_BEST_OF_N="${NUM_QUERIES_BEST_OF_N:-8}"
USE_PARALLEL_INFERENCE="${USE_PARALLEL_INFERENCE:-auto}"
AVAILABLE_GPUS="${AVAILABLE_GPUS:-}"
PARALLEL_TIMEOUT="${PARALLEL_TIMEOUT:-60}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_ID_NOTE="${RUN_ID_NOTE:-robocasa-8gpu-bon${NUM_QUERIES_BEST_OF_N}-seed${SEED}_${RUN_TAG}}"
LOCAL_LOG_DIR="${LOCAL_LOG_DIR:-/mnt/share/codes/kimi/hyt/long_horizon/generated/robocasa_eval_logs}"
SAVE_ROLLOUT_VIDEOS="${SAVE_ROLLOUT_VIDEOS:-True}"
SAVE_FUTURE_PREDICTION_VIDEOS="${SAVE_FUTURE_PREDICTION_VIDEOS:-True}"

CHUNK_SIZE="${CHUNK_SIZE:-32}"
NUM_OPEN_LOOP_STEPS="${NUM_OPEN_LOOP_STEPS:-16}"
NUM_DENOISING_STEPS_ACTION="${NUM_DENOISING_STEPS_ACTION:-5}"
BELIEF_MODE="${BELIEF_MODE:-none}"
BELIEF_BUILDER_VERSION="${BELIEF_BUILDER_VERSION:-${COSMOS_BELIEF_BUILDER_VERSION:-v1}}"
BELIEF_MAX_TOKENS="${BELIEF_MAX_TOKENS:-8}"
BELIEF_TOKEN_FEATURE_DIM="${BELIEF_TOKEN_FEATURE_DIM:-64}"

require_path() {
  local path="$1"
  local label="$2"
  if [[ ! -e "${path}" ]]; then
    echo "ERROR: missing ${label}: ${path}" >&2
    exit 2
  fi
}

abspath_existing() {
  readlink -f "$1"
}

require_path "${PYTHON}" "python"
require_path "${COSMOS_REPO}" "Cosmos Policy repo"
require_path "${ROBOCASA_REPO}" "RoboCasa Cosmos repo"
if [[ -d "${CKPT_PATH}" && ! -f "${CKPT_PATH}/.metadata" && ! -f "${CKPT_PATH}/model/.metadata" ]]; then
  if [[ -f "${CKPT_PATH}/Cosmos-Policy-RoboCasa-Predict2-2B.pt" ]]; then
    echo "CKPT_PATH points to a non-DCP directory; using contained .pt checkpoint instead."
    CKPT_PATH="${CKPT_PATH}/Cosmos-Policy-RoboCasa-Predict2-2B.pt"
  fi
fi
require_path "${CKPT_PATH}" "RoboCasa policy checkpoint"
require_path "${DATASET_STATS}" "RoboCasa dataset statistics"
require_path "${T5_EMBEDDINGS}" "RoboCasa T5 embeddings"
require_path "${TOKENIZER_PATH}" "Cosmos Predict2 tokenizer"

PYTHON="$(abspath_existing "${PYTHON}")"
COSMOS_REPO="$(abspath_existing "${COSMOS_REPO}")"
ROBOCASA_REPO="$(abspath_existing "${ROBOCASA_REPO}")"
CKPT_PATH="$(abspath_existing "${CKPT_PATH}")"
DATASET_STATS="$(abspath_existing "${DATASET_STATS}")"
T5_EMBEDDINGS="$(abspath_existing "${T5_EMBEDDINGS}")"
TOKENIZER_PATH="$(abspath_existing "${TOKENIZER_PATH}")"

mkdir -p "${LOCAL_LOG_DIR}"

export HTTP_PROXY="${HTTP_PROXY:-http://10.0.0.14:18000}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://10.0.0.14:18000}"
export http_proxy="${http_proxy:-${HTTP_PROXY}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY}}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${GPUS%%,*}}"
if [[ "${RESPECT_CUDA_VISIBLE_DEVICES:-false}" == "true" && -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Respecting existing CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
else
  export CUDA_VISIBLE_DEVICES="${GPUS}"
fi
if [[ -z "${AVAILABLE_GPUS}" ]]; then
  AVAILABLE_GPUS="${GPUS}"
fi
if [[ "${USE_PARALLEL_INFERENCE}" == "auto" ]]; then
  if [[ "${NUM_QUERIES_BEST_OF_N}" -gt 1 ]]; then
    USE_PARALLEL_INFERENCE=true
  else
    USE_PARALLEL_INFERENCE=false
  fi
fi
export HF_HOME="${HF_HOME:-/mnt/share/datasets/.hf_cache}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${ROBOCASA_REPO}:${COSMOS_REPO}:${PYTHONPATH:-}"
export COSMOS_POLICY_TOKENIZER_PATH="${TOKENIZER_PATH}"

echo "RoboCasa Cosmos Policy eval"
echo "  task=${TASK_NAME}"
echo "  trials=${TRIALS_PER_TASK}"
echo "  seed=${SEED}"
echo "  gpus=${GPUS}"
echo "  best_of_n=${NUM_QUERIES_BEST_OF_N}"
echo "  parallel_inference=${USE_PARALLEL_INFERENCE}"
echo "  config=${CONFIG}"
echo "  belief_mode=${BELIEF_MODE}"
echo "  belief_builder_version=${BELIEF_BUILDER_VERSION}"
echo "  ckpt=${CKPT_PATH}"
echo "  log_dir=${LOCAL_LOG_DIR}"
echo "  save_rollout_videos=${SAVE_ROLLOUT_VIDEOS}"

VISIBLE_GPU_COUNT=$("${PYTHON}" - <<'PY'
import torch
print(torch.cuda.device_count())
PY
)
if [[ "${VISIBLE_GPU_COUNT}" -lt "${NUM_QUERIES_BEST_OF_N}" ]]; then
  echo "ERROR: visible CUDA devices=${VISIBLE_GPU_COUNT}, but NUM_QUERIES_BEST_OF_N=${NUM_QUERIES_BEST_OF_N}." >&2
  exit 2
fi
if [[ "${USE_PARALLEL_INFERENCE}" == "true" && "${NUM_QUERIES_BEST_OF_N}" -le 1 ]]; then
  echo "ERROR: USE_PARALLEL_INFERENCE=true requires NUM_QUERIES_BEST_OF_N > 1." >&2
  exit 2
fi
if [[ "${DRY_RUN:-false}" == "true" ]]; then
  echo "DRY_RUN=true: preflight passed; not launching evaluation."
  exit 0
fi

cd "${COSMOS_REPO}"
exec "${PYTHON}" -m cosmos_policy.experiments.robot.robocasa.run_robocasa_eval \
  --config "${CONFIG}" \
  --ckpt_path "${CKPT_PATH}" \
  --config_file cosmos_policy/config/config.py \
  --use_wrist_image True \
  --num_wrist_images 1 \
  --use_proprio True \
  --normalize_proprio True \
  --unnormalize_actions True \
  --dataset_stats_path "${DATASET_STATS}" \
  --t5_text_embeddings_path "${T5_EMBEDDINGS}" \
  --trained_with_image_aug True \
  --chunk_size "${CHUNK_SIZE}" \
  --num_open_loop_steps "${NUM_OPEN_LOOP_STEPS}" \
  --task_name "${TASK_NAME}" \
  --num_trials_per_task "${TRIALS_PER_TASK}" \
  --run_id_note "${RUN_ID_NOTE}" \
  --local_log_dir "${LOCAL_LOG_DIR}" \
  --seed "${SEED}" \
  --randomize_seed False \
  --deterministic True \
  --use_variance_scale False \
  --use_jpeg_compression True \
  --flip_images True \
  --num_denoising_steps_action "${NUM_DENOISING_STEPS_ACTION}" \
  --num_denoising_steps_future_state 1 \
  --num_denoising_steps_value 1 \
  --data_collection False \
  --save_rollout_videos "${SAVE_ROLLOUT_VIDEOS}" \
  --save_future_prediction_videos "${SAVE_FUTURE_PREDICTION_VIDEOS}" \
  --use_parallel_inference "${USE_PARALLEL_INFERENCE}" \
  --num_queries_best_of_n "${NUM_QUERIES_BEST_OF_N}" \
  --available_gpus "${AVAILABLE_GPUS}" \
  --parallel_timeout "${PARALLEL_TIMEOUT}" \
  --belief_mode "${BELIEF_MODE}" \
  --belief_builder_version "${BELIEF_BUILDER_VERSION}" \
  --belief_max_tokens "${BELIEF_MAX_TOKENS}" \
  --belief_token_feature_dim "${BELIEF_TOKEN_FEATURE_DIM}"

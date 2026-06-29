#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COSMOS_REPO="${COSMOS_REPO:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-/mnt/share/codes/conda-envs/cosmos_policy_py310/bin/python}"
BASE_DATASETS_DIR="${BASE_DATASETS_DIR:-/mnt/share/datasets}"
DATASET_DIR="${DATASET_DIR:-${BASE_DATASETS_DIR}/RoboCasa-Cosmos-Policy}"
SIBLING_ROOT="$(cd "${COSMOS_REPO}/.." && pwd)"
ROBOCASA_REPO="${ROBOCASA_REPO:-${SIBLING_ROOT}/robocasa-cosmos-policy}"

BASE_MODEL_DIR="${BASE_MODEL_DIR:-/mnt/share/codes/kimi/hyt/checkpoints/nvidia/Cosmos-Predict2-2B-Video2World}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${BASE_MODEL_DIR}/tokenizer/tokenizer.pth}"
MEMFIX_CKPT="${MEMFIX_CKPT:-/mnt/share/codes/kimi/hyt/long_horizon/generated/cosmos_robocasa_50demos_train_runs/cosmos_policy/cosmos_v2_finetune/robocasa_50demos_predict2_2b_32gpu_memfix/checkpoints/iter_000041000}"
CKPT_PATH="${CKPT_PATH:-${MEMFIX_CKPT}}"

EXPERIMENT="${EXPERIMENT:-cosmos_predict2_2b_480p_robocasa_50_demos_per_task_causal_belief}"
RUN_NAME="${RUN_NAME:-robocasa_memfix41000_causal_belief_v3_intervention_frozendit_stale32_b16_lr2e5_3000it}"
JOB_PROJECT="${JOB_PROJECT:-cosmos_policy}"
JOB_GROUP="${JOB_GROUP:-cosmos_v2_finetune}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/share/codes/kimi/hyt/long_horizon/generated/cosmos_robocasa_causal_belief_v3_train_runs}"

MANIFEST_DIR="${MANIFEST_DIR:-/mnt/share/codes/kimi/hyt/long_horizon/generated/robocasa_causal_belief_v3_intervention_50demos}"
MANIFEST_PATH="${MANIFEST_PATH:-${MANIFEST_DIR}/belief_manifest.jsonl}"
MANIFEST_REPORT="${MANIFEST_REPORT:-${MANIFEST_DIR}/audit_report.json}"
MANIFEST_READY="${MANIFEST_READY:-${MANIFEST_PATH}.ready}"
MANIFEST_AUTO_BUILD="${MANIFEST_AUTO_BUILD:-true}"
MANIFEST_REBUILD="${MANIFEST_REBUILD:-false}"
MANIFEST_INCLUDE_ROLLOUTS="${MANIFEST_INCLUDE_ROLLOUTS:-false}"
MANIFEST_MAX_RECORDS="${MANIFEST_MAX_RECORDS:-}"
MANIFEST_STRIDE="${MANIFEST_STRIDE:-1}"

NNODES="${NNODES:-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-12349}"
FSDP_SHARD_SIZE="${FSDP_SHARD_SIZE:-$((NNODES * NPROC_PER_NODE))}"
MAX_ITER="${MAX_ITER:-3000}"
SAVE_ITER="${SAVE_ITER:-500}"
LOGGING_ITER="${LOGGING_ITER:-10}"
GRAD_ACCUM_ITER="${GRAD_ACCUM_ITER:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-2}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
PIN_MEMORY="${PIN_MEMORY:-true}"
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-true}"
LAZY_LOAD_DEMOS="${LAZY_LOAD_DEMOS:-true}"
OPTIMIZER_LR="${OPTIMIZER_LR:-2e-5}"
SCHEDULER_WARMUP_STEPS="${SCHEDULER_WARMUP_STEPS:-300}"
WANDB_MODE="${WANDB_MODE:-disabled}"
LOAD_TRAINING_STATE="${LOAD_TRAINING_STATE:-false}"
STRICT_RESUME="${STRICT_RESUME:-false}"
DRY_RUN="${DRY_RUN:-false}"
PRINT_ONLY="${PRINT_ONLY:-false}"

export COSMOS_BELIEF_BUILDER_VERSION="${COSMOS_BELIEF_BUILDER_VERSION:-v3_intervention}"
export COSMOS_MEMORY_FRAME_MANIFEST="${COSMOS_MEMORY_FRAME_MANIFEST:-${MANIFEST_PATH}}"
export COSMOS_MEMORY_FRAME_VARIANT="${COSMOS_MEMORY_FRAME_VARIANT:-online}"
export COSMOS_MEMORY_FRAME_NEGATIVE_VARIANT="${COSMOS_MEMORY_FRAME_NEGATIVE_VARIANT:-stale_t32}"
export COSMOS_MEMORY_FRAME_MISSING_POLICY="${COSMOS_MEMORY_FRAME_MISSING_POLICY:-error}"
export COSMOS_MEMORY_DEMONSTRATION_SAMPLING_PROB="${COSMOS_MEMORY_DEMONSTRATION_SAMPLING_PROB:-1.0}"
export COSMOS_MEMORY_SUCCESS_ROLLOUT_SAMPLING_PROB="${COSMOS_MEMORY_SUCCESS_ROLLOUT_SAMPLING_PROB:-0.7}"
export COSMOS_MEMORY_ROLLOUT_DATA_DIR="${COSMOS_MEMORY_ROLLOUT_DATA_DIR:-}"

export COSMOS_ADAPTER_STATE_USE_TYPED_TOKENS="${COSMOS_ADAPTER_STATE_USE_TYPED_TOKENS:-true}"
export COSMOS_ADAPTER_STATE_MAX_TOKENS="${COSMOS_ADAPTER_STATE_MAX_TOKENS:-8}"
export COSMOS_ADAPTER_STATE_TOKEN_FEATURE_DIM="${COSMOS_ADAPTER_STATE_TOKEN_FEATURE_DIM:-64}"
export COSMOS_ADAPTER_STATE_INJECTION_MODE="${COSMOS_ADAPTER_STATE_INJECTION_MODE:-pcmb_crossattn}"
export COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_ENABLED="${COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_ENABLED:-true}"
export COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_DIM="${COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_DIM:-2048}"
export COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_GATE_INIT="${COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_GATE_INIT:-1.0}"
export COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_ZERO_INIT_OUTPUT="${COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_ZERO_INIT_OUTPUT:-true}"
export COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_RETRIEVAL_NUM_QUERIES="${COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_RETRIEVAL_NUM_QUERIES:-10}"
export COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_RETRIEVAL_GATE_INIT="${COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_RETRIEVAL_GATE_INIT:-0.0}"
export COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_INCLUDE_RAW_TOKENS="${COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_INCLUDE_RAW_TOKENS:-true}"
export COSMOS_ADAPTER_STATE_ZERO_PRESERVE="${COSMOS_ADAPTER_STATE_ZERO_PRESERVE:-true}"
export COSMOS_ADAPTER_STATE_FREEZE_DIT="${COSMOS_ADAPTER_STATE_FREEZE_DIT:-true}"
export COSMOS_ADAPTER_STATE_DIT_TRAINABLE_PATTERNS="${COSMOS_ADAPTER_STATE_DIT_TRAINABLE_PATTERNS:-belief_cross_attn,layer_norm_belief_attn,belief_cross_gate}"
export COSMOS_ADAPTER_STATE_POSITIVE_ZERO_LOSS_WEIGHT="${COSMOS_ADAPTER_STATE_POSITIVE_ZERO_LOSS_WEIGHT:-0.12}"
export COSMOS_ADAPTER_STATE_POSITIVE_ZERO_MARGIN="${COSMOS_ADAPTER_STATE_POSITIVE_ZERO_MARGIN:-0.003}"
export COSMOS_ADAPTER_STATE_COUNTERFACTUAL_LOSS_WEIGHT="${COSMOS_ADAPTER_STATE_COUNTERFACTUAL_LOSS_WEIGHT:-0.20}"
export COSMOS_ADAPTER_STATE_COUNTERFACTUAL_MARGIN="${COSMOS_ADAPTER_STATE_COUNTERFACTUAL_MARGIN:-0.006}"
export COSMOS_ADAPTER_STATE_BEHAVIOR_NEGATIVE_LOSS_WEIGHT="${COSMOS_ADAPTER_STATE_BEHAVIOR_NEGATIVE_LOSS_WEIGHT:-0.0}"
export COSMOS_ACTION_LOSS_MULTIPLIER="${COSMOS_ACTION_LOSS_MULTIPLIER:-1}"

DEMONSTRATION_SAMPLING_PROB="${DEMONSTRATION_SAMPLING_PROB:-${COSMOS_MEMORY_DEMONSTRATION_SAMPLING_PROB}}"
SUCCESS_ROLLOUT_SAMPLING_PROB="${SUCCESS_ROLLOUT_SAMPLING_PROB:-${COSMOS_MEMORY_SUCCESS_ROLLOUT_SAMPLING_PROB}}"
ROLLOUT_DATA_DIR_OVERRIDE="${ROLLOUT_DATA_DIR_OVERRIDE:-__EMPTY__}"
ACTION_LOSS_MULTIPLIER="${ACTION_LOSS_MULTIPLIER:-${COSMOS_ACTION_LOSS_MULTIPLIER}}"

require_path() {
  local path="$1"
  local label="$2"
  if [[ ! -e "${path}" ]]; then
    echo "ERROR: missing ${label}: ${path}" >&2
    exit 2
  fi
}

is_uint() {
  [[ "${1:-}" =~ ^[0-9]+$ ]]
}

bool_lower() {
  case "${1,,}" in
    1|true|yes|y|on) echo true ;;
    0|false|no|n|off) echo false ;;
    *)
      echo "ERROR: expected boolean, got: $1" >&2
      exit 2
      ;;
  esac
}

short_hostname() {
  hostname -s 2>/dev/null || hostname 2>/dev/null || true
}

infer_node_rank_from_hostname() {
  local host
  host="$(short_hostname)"
  if [[ "$host" =~ -master-([0-9]+)$ ]]; then
    echo "${BASH_REMATCH[1]}"
    return 0
  fi
  if [[ "$host" =~ -worker-([0-9]+)$ ]]; then
    echo $((BASH_REMATCH[1] + ${WORKER_RANK_OFFSET:-1}))
    return 0
  fi
  return 1
}

candidate_master_hosts_from_hostname() {
  local host="$1"
  [[ -z "$host" ]] && return 0
  if [[ "$host" =~ ^(.+)-worker-[0-9]+$ ]]; then
    echo "${BASH_REMATCH[1]}-master-0"
    echo "${BASH_REMATCH[1]}-worker-0"
  fi
  if [[ "$host" =~ ^(.+)-master-[0-9]+$ ]]; then
    echo "${BASH_REMATCH[1]}-master-0"
  fi
}

first_resolvable_or_first() {
  local first=""
  local cand
  while IFS= read -r cand; do
    [[ -z "$cand" ]] && continue
    [[ -z "$first" ]] && first="$cand"
    if command -v getent >/dev/null 2>&1 && getent hosts "$cand" >/dev/null 2>&1; then
      echo "$cand"
      return 0
    fi
  done
  [[ -n "$first" ]] && echo "$first"
}

infer_master_addr() {
  local endpoint host job
  for key in PET_MASTER_ADDR TORCH_MASTER_ADDR MASTER_HOST MASTER_IP; do
    if [[ -n "${!key:-}" ]]; then
      echo "${!key}"
      return 0
    fi
  done
  for key in PET_RDZV_ENDPOINT TORCHELASTIC_RENDEZVOUS_ENDPOINT RDZV_ENDPOINT; do
    endpoint="${!key:-}"
    if [[ -n "$endpoint" ]]; then
      echo "${endpoint%%:*}"
      return 0
    fi
  done
  host="$(short_hostname)"
  job="${JOB_NAME:-${PYTORCH_JOB_NAME:-${PET_JOB_NAME:-}}}"
  {
    candidate_master_hosts_from_hostname "$host"
    if [[ -n "$job" ]]; then
      echo "$job-master-0"
      echo "$job-worker-0"
    fi
  } | awk 'NF && !seen[$0]++' | first_resolvable_or_first
}

if [[ -z "${NODE_RANK:-}" ]]; then
  if [[ -n "${PET_NODE_RANK:-}" ]]; then
    NODE_RANK="$PET_NODE_RANK"
  elif [[ -n "${GROUP_RANK:-}" ]]; then
    NODE_RANK="$GROUP_RANK"
  elif is_uint "${RANK:-}" && is_uint "${LOCAL_WORLD_SIZE:-}" && [[ "$LOCAL_WORLD_SIZE" -gt 0 ]]; then
    NODE_RANK=$((RANK / LOCAL_WORLD_SIZE))
  elif inferred_rank="$(infer_node_rank_from_hostname)"; then
    NODE_RANK="$inferred_rank"
  else
    NODE_RANK=0
  fi
fi

MASTER_ADDR="${MASTER_ADDR:-}"
if [[ "$NNODES" -gt 1 && -z "$MASTER_ADDR" ]]; then
  MASTER_ADDR="$(infer_master_addr)"
fi
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
if [[ "$NNODES" -gt 1 && ( "$MASTER_ADDR" == "127.0.0.1" || "$MASTER_ADDR" == "localhost" ) && "${ALLOW_LOCALHOST_MASTER:-false}" != "true" ]]; then
  echo "ERROR: set MASTER_ADDR to the reachable IP/hostname of node rank 0." >&2
  exit 2
fi

PIN_MEMORY="$(bool_lower "$PIN_MEMORY")"
PERSISTENT_WORKERS="$(bool_lower "$PERSISTENT_WORKERS")"
LAZY_LOAD_DEMOS="$(bool_lower "$LAZY_LOAD_DEMOS")"
LOAD_TRAINING_STATE="$(bool_lower "$LOAD_TRAINING_STATE")"
STRICT_RESUME="$(bool_lower "$STRICT_RESUME")"
DRY_RUN="$(bool_lower "$DRY_RUN")"
PRINT_ONLY="$(bool_lower "$PRINT_ONLY")"

require_path "${PYTHON}" "python"
require_path "${COSMOS_REPO}" "Cosmos Policy repo"
require_path "${ROBOCASA_REPO}" "RoboCasa Cosmos repo"
require_path "${DATASET_DIR}/success_only" "RoboCasa success_only dataset"
if [[ "${MANIFEST_INCLUDE_ROLLOUTS}" == "true" || -n "${COSMOS_MEMORY_ROLLOUT_DATA_DIR}" ]]; then
  require_path "${DATASET_DIR}/all_episodes" "RoboCasa all_episodes dataset"
fi
require_path "${DATASET_DIR}/success_only/t5_embeddings.pkl" "RoboCasa T5 embeddings"
require_path "${DATASET_DIR}/success_only/dataset_statistics.json" "RoboCasa dataset statistics"
require_path "${CKPT_PATH}" "base RoboCasa policy checkpoint"
require_path "${TOKENIZER_PATH}" "Cosmos Predict2 tokenizer"

export HTTP_PROXY="${HTTP_PROXY:-http://10.0.0.14:18000}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://10.0.0.14:18000}"
export http_proxy="${http_proxy:-${HTTP_PROXY}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY}}"
export BASE_DATASETS_DIR
export HF_HOME="${HF_HOME:-/mnt/share/datasets/.hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export IMAGINAIRE_OUTPUT_ROOT="$OUTPUT_ROOT"
export COSMOS_POLICY_TOKENIZER_PATH="$TOKENIZER_PATH"
export COSMOS_DEFER_CONFIG_CHECKPOINT_DOWNLOAD="${COSMOS_DEFER_CONFIG_CHECKPOINT_DOWNLOAD:-true}"
export COSMOS_DEFER_FSDP_FOR_PT_LOAD="${COSMOS_DEFER_FSDP_FOR_PT_LOAD:-true}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="${ROBOCASA_REPO}:${COSMOS_REPO}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"

build_manifest_part() {
  local data_dir="$1"
  local output_dir="$2"
  local manifest_path="$3"
  local build_cmd=(
    "${PYTHON}" "${COSMOS_REPO}/scripts/robocasa_belief/build_causal_belief_manifest.py"
    --data-dir "${data_dir}"
    --output-dir "${output_dir}"
    --manifest-path "${manifest_path}"
    --builder-version "${COSMOS_BELIEF_BUILDER_VERSION}"
    --stride "${MANIFEST_STRIDE}"
    --max-tokens "${COSMOS_ADAPTER_STATE_MAX_TOKENS}"
    --feature-dim "${COSMOS_ADAPTER_STATE_TOKEN_FEATURE_DIM}"
  )
  if [[ -n "${MANIFEST_MAX_RECORDS}" ]]; then
    build_cmd+=(--max-records "${MANIFEST_MAX_RECORDS}")
  fi
  printf 'Building manifest part:'
  printf ' %q' "${build_cmd[@]}"
  printf '\n'
  "${build_cmd[@]}"
}

mkdir -p "${MANIFEST_DIR}"
if [[ "${MANIFEST_AUTO_BUILD}" == "true" ]]; then
  if [[ "${NODE_RANK}" == "0" ]]; then
    if [[ "${MANIFEST_REBUILD}" == "true" || ! -s "${MANIFEST_READY}" || ! -s "${MANIFEST_PATH}" ]]; then
      rm -f "${MANIFEST_READY}"
      success_dir="${MANIFEST_DIR}/success_only_build"
      all_dir="${MANIFEST_DIR}/all_episodes_build"
      success_manifest="${success_dir}/belief_manifest.jsonl"
      all_manifest="${all_dir}/belief_manifest.jsonl"
      mkdir -p "${success_dir}" "${all_dir}"
      build_manifest_part "${DATASET_DIR}/success_only" "${success_dir}" "${success_manifest}"
      if [[ "${MANIFEST_INCLUDE_ROLLOUTS}" == "true" ]]; then
        build_manifest_part "${DATASET_DIR}/all_episodes" "${all_dir}" "${all_manifest}"
        tmp_manifest="${MANIFEST_PATH}.tmp"
        cat "${success_manifest}" "${all_manifest}" > "${tmp_manifest}"
        mv "${tmp_manifest}" "${MANIFEST_PATH}"
      else
        cp "${success_manifest}" "${MANIFEST_PATH}"
      fi
      "${PYTHON}" "${COSMOS_REPO}/scripts/robocasa_belief/audit_causal_belief_manifest.py" \
        --manifest "${MANIFEST_PATH}" \
        --max-tokens "${COSMOS_ADAPTER_STATE_MAX_TOKENS}" \
        --feature-dim "${COSMOS_ADAPTER_STATE_TOKEN_FEATURE_DIM}" \
        --report "${MANIFEST_REPORT}"
      {
        echo "manifest=${MANIFEST_PATH}"
        echo "report=${MANIFEST_REPORT}"
        echo "builder_version=${COSMOS_BELIEF_BUILDER_VERSION}"
        echo "negative_variant=${COSMOS_MEMORY_FRAME_NEGATIVE_VARIANT}"
        echo "include_rollouts=${MANIFEST_INCLUDE_ROLLOUTS}"
        echo "created_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      } > "${MANIFEST_READY}"
    else
      echo "Reusing audited manifest: ${MANIFEST_PATH}"
    fi
  else
    echo "Waiting for audited manifest from rank0: ${MANIFEST_READY}"
    for _ in $(seq 1 720); do
      [[ -s "${MANIFEST_READY}" && -s "${MANIFEST_PATH}" ]] && break
      sleep 10
    done
    if [[ ! -s "${MANIFEST_READY}" || ! -s "${MANIFEST_PATH}" ]]; then
      echo "ERROR: audited manifest was not created: ${MANIFEST_PATH}" >&2
      exit 2
    fi
  fi
fi

LOCAL_JOB_DIR="${OUTPUT_ROOT}/${JOB_PROJECT}/${JOB_GROUP}/${RUN_NAME}"
LATEST_CKPT_FILE="${LOCAL_JOB_DIR}/checkpoints/latest_checkpoint.txt"
if [[ -s "$LATEST_CKPT_FILE" && "$LOAD_TRAINING_STATE" != "true" && "${ALLOW_RESTART_FROM_BASE:-false}" != "true" ]]; then
  echo "ERROR: existing checkpoint found for RUN_NAME=${RUN_NAME}: ${LATEST_CKPT_FILE}" >&2
  echo "Set LOAD_TRAINING_STATE=true to resume, change RUN_NAME, or set ALLOW_RESTART_FROM_BASE=true." >&2
  exit 2
fi

cmd=("${PYTHON}" -m torch.distributed.run)
if [[ "$NNODES" -gt 1 ]]; then
  cmd+=("--nnodes=$NNODES" "--node_rank=$NODE_RANK" "--master_addr=$MASTER_ADDR" "--master_port=$MASTER_PORT")
else
  cmd+=(--standalone)
fi
cmd+=(
  "--nproc_per_node=$NPROC_PER_NODE"
  -m cosmos_policy.scripts.train
  --config=cosmos_policy/config/config.py
)
if [[ "$DRY_RUN" == "true" ]]; then
  cmd+=(--dryrun)
fi
cmd+=(
  --
  "experiment=$EXPERIMENT"
  "checkpoint.load_path=$CKPT_PATH"
  "checkpoint.load_training_state=$LOAD_TRAINING_STATE"
  "checkpoint.strict_resume=$STRICT_RESUME"
  "checkpoint.save_iter=$SAVE_ITER"
  "model.config.fsdp_shard_size=$FSDP_SHARD_SIZE"
  "trainer.max_iter=$MAX_ITER"
  "trainer.logging_iter=$LOGGING_ITER"
  "trainer.grad_accum_iter=$GRAD_ACCUM_ITER"
  "trainer.run_validation=false"
  "trainer.run_validation_on_start=false"
  "dataloader_train.batch_size=$BATCH_SIZE"
  "dataloader_train.num_workers=$NUM_WORKERS"
  "dataloader_train.pin_memory=$PIN_MEMORY"
  "dataloader_train.persistent_workers=$PERSISTENT_WORKERS"
  "dataloader_train.dataset.lazy_load_demos=$LAZY_LOAD_DEMOS"
  "job.project=$JOB_PROJECT"
  "job.group=$JOB_GROUP"
  "job.name=$RUN_NAME"
  "job.wandb_mode=$WANDB_MODE"
)
if [[ -n "$PREFETCH_FACTOR" && "$NUM_WORKERS" -gt 0 ]]; then
  cmd+=("dataloader_train.prefetch_factor=$PREFETCH_FACTOR")
fi
cmd+=(
  "optimizer.lr=$OPTIMIZER_LR"
  "scheduler.warm_up_steps=[$SCHEDULER_WARMUP_STEPS,0]"
  "dataloader_train.dataset.demonstration_sampling_prob=$DEMONSTRATION_SAMPLING_PROB"
  "dataloader_train.dataset.success_rollout_sampling_prob=$SUCCESS_ROLLOUT_SAMPLING_PROB"
  "model.config.action_loss_multiplier=$ACTION_LOSS_MULTIPLIER"
)
if [[ "$ROLLOUT_DATA_DIR_OVERRIDE" == "__EMPTY__" ]]; then
  cmd+=("dataloader_train.dataset.rollout_data_dir=")
elif [[ -n "$ROLLOUT_DATA_DIR_OVERRIDE" ]]; then
  cmd+=("dataloader_train.dataset.rollout_data_dir=$ROLLOUT_DATA_DIR_OVERRIDE")
fi

echo "RoboCasa belief v3 intervention training"
echo "  repo=${COSMOS_REPO}"
echo "  run_name=${RUN_NAME}"
echo "  ckpt=${CKPT_PATH}"
echo "  manifest=${MANIFEST_PATH}"
echo "  builder=${COSMOS_BELIEF_BUILDER_VERSION}"
echo "  nnodes=${NNODES} node_rank=${NODE_RANK} nproc_per_node=${NPROC_PER_NODE}"
echo "  batch_per_gpu=${BATCH_SIZE} global_batch=$((BATCH_SIZE * NPROC_PER_NODE * NNODES * GRAD_ACCUM_ITER))"
echo "  lr=${OPTIMIZER_LR} action_loss_multiplier=${ACTION_LOSS_MULTIPLIER}"
echo "  positive_zero=${COSMOS_ADAPTER_STATE_POSITIVE_ZERO_LOSS_WEIGHT}/${COSMOS_ADAPTER_STATE_POSITIVE_ZERO_MARGIN}"
echo "  counterfactual=${COSMOS_ADAPTER_STATE_COUNTERFACTUAL_LOSS_WEIGHT}/${COSMOS_ADAPTER_STATE_COUNTERFACTUAL_MARGIN}"
printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

cd "${COSMOS_REPO}"
if [[ "$PRINT_ONLY" == "true" ]]; then
  exit 0
fi
exec "${cmd[@]}"

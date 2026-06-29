#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_ONE="${RUN_ONE:-${SCRIPT_DIR}/eval_causal_belief_8gpu.sh}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/share/codes/kimi/hyt/long_horizon/generated/robocasa_eval_logs/all_tasks_partitioned_${RUN_TAG}}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
GPUS_PER_TASK="${GPUS_PER_TASK:-1}"
SLOTS_PER_GROUP="${SLOTS_PER_GROUP:-2}"
TRIALS_PER_TASK="${TRIALS_PER_TASK:-50}"
SEEDS="${SEEDS:-195}"
PARALLEL_TIMEOUT="${PARALLEL_TIMEOUT:-60}"
USE_PARALLEL_INFERENCE="${USE_PARALLEL_INFERENCE:-auto}"
SAVE_ROLLOUT_VIDEOS="${SAVE_ROLLOUT_VIDEOS:-False}"
SAVE_FUTURE_PREDICTION_VIDEOS="${SAVE_FUTURE_PREDICTION_VIDEOS:-False}"

TASKS="${TASKS:-\
PnPCounterToCab PnPCabToCounter PnPCounterToSink PnPSinkToCounter \
PnPCounterToMicrowave PnPMicrowaveToCounter PnPCounterToStove PnPStoveToCounter \
OpenSingleDoor CloseSingleDoor OpenDoubleDoor CloseDoubleDoor \
OpenDrawer CloseDrawer \
TurnOnStove TurnOffStove \
TurnOnSinkFaucet TurnOffSinkFaucet TurnSinkSpout \
CoffeeSetupMug CoffeeServeMug CoffeePressButton \
TurnOnMicrowave TurnOffMicrowave}"

if [[ ! -x "${RUN_ONE}" ]]; then
  echo "ERROR: missing executable RUN_ONE=${RUN_ONE}" >&2
  exit 2
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "ERROR: flock is required for the shared task queue." >&2
  exit 2
fi
if [[ "${GPUS_PER_TASK}" -lt 1 || "${SLOTS_PER_GROUP}" -lt 1 ]]; then
  echo "ERROR: GPUS_PER_TASK and SLOTS_PER_GROUP must be >= 1" >&2
  exit 2
fi

IFS=',' read -r -a RAW_GPU_LIST <<<"${GPUS}"
declare -a GPU_LIST=()
for gpu in "${RAW_GPU_LIST[@]}"; do
  gpu="${gpu//[[:space:]]/}"
  [[ -n "${gpu}" ]] && GPU_LIST+=("${gpu}")
done
if [[ "${#GPU_LIST[@]}" -lt 1 ]]; then
  echo "ERROR: no GPUs were parsed from GPUS=${GPUS}" >&2
  exit 2
fi

declare -a GPU_GROUPS=()
declare -a AVAILABLE_GPU_GROUPS=()
for ((start = 0; start < ${#GPU_LIST[@]}; start += GPUS_PER_TASK)); do
  group=()
  available=()
  for ((offset = 0; offset < GPUS_PER_TASK && start + offset < ${#GPU_LIST[@]}; offset++)); do
    group+=("${GPU_LIST[start + offset]}")
    available+=("${offset}")
  done
  GPU_GROUPS+=("$(IFS=,; echo "${group[*]}")")
  AVAILABLE_GPU_GROUPS+=("$(IFS=,; echo "${available[*]}")")
done

mkdir -p "${OUTPUT_DIR}/launch_logs"
TASK_QUEUE="${OUTPUT_DIR}/task_queue.tsv"
FAILURES_FILE="${OUTPUT_DIR}/failures.tsv"
QUEUE_LOCK="${OUTPUT_DIR}/task_queue.lock"
: >"${TASK_QUEUE}"
: >"${FAILURES_FILE}"

for seed in ${SEEDS}; do
  for task in ${TASKS}; do
    printf '%s\t%s\n' "${task}" "${seed}" >>"${TASK_QUEUE}"
  done
done

echo "RoboCasa ckpt-task global-queue eval"
echo "  output_dir=${OUTPUT_DIR}"
echo "  seeds=${SEEDS}"
echo "  trials_per_task=${TRIALS_PER_TASK}"
echo "  physical_gpus=${GPUS}"
echo "  gpus_per_task=${GPUS_PER_TASK}"
echo "  slots_per_group=${SLOTS_PER_GROUP}"
echo "  save_rollout_videos=${SAVE_ROLLOUT_VIDEOS}"
echo "  groups=${GPU_GROUPS[*]}"
echo "  tasks=$(wc -l <"${TASK_QUEUE}")"

get_next_item() {
  (
    flock -x 9
    if [[ ! -s "${TASK_QUEUE}" ]]; then
      exit 1
    fi
    head -n 1 "${TASK_QUEUE}"
    tail -n +2 "${TASK_QUEUE}" >"${TASK_QUEUE}.tmp"
    mv "${TASK_QUEUE}.tmp" "${TASK_QUEUE}"
  ) 9>"${QUEUE_LOCK}"
}

record_failure() {
  local group_idx="$1"
  local task="$2"
  local seed="$3"
  local status="$4"
  local log_path="$5"
  (
    flock -x 9
    printf '%s\t%s\t%s\t%s\t%s\n' "${group_idx}" "${task}" "${seed}" "${status}" "${log_path}" >>"${FAILURES_FILE}"
  ) 9>"${QUEUE_LOCK}"
}

run_group_worker() {
  local group_idx="$1"
  local slot_idx="$2"
  local physical_gpus="${GPU_GROUPS[group_idx]}"
  local available_gpus="${AVAILABLE_GPU_GROUPS[group_idx]}"
  local group_size
  group_size=$(awk -F',' '{print NF}' <<<"${physical_gpus}")
  local best_of_n="${NUM_QUERIES_BEST_OF_N:-${group_size}}"

  if [[ "${best_of_n}" -gt "${group_size}" ]]; then
    echo "ERROR: group ${group_idx} has ${group_size} GPU(s), but NUM_QUERIES_BEST_OF_N=${best_of_n}" >&2
    exit 2
  fi

  while true; do
    local item
    if ! item="$(get_next_item)"; then
      break
    fi

    local task seed safe_task log_path note
    IFS=$'\t' read -r task seed <<<"${item}"
    safe_task="${task//[^A-Za-z0-9_]/_}"
    log_path="${OUTPUT_DIR}/launch_logs/launch_g${group_idx}s${slot_idx}_${safe_task}_seed${seed}_${RUN_TAG}.log"
    note="partition-g${group_idx}s${slot_idx}-${safe_task}-bon${best_of_n}-seed${seed}_${RUN_TAG}"

    echo "Launching group=${group_idx} slot=${slot_idx} physical_gpus=${physical_gpus} task=${task} seed=${seed} log=${log_path}"
    set +e
    (
      TASK_NAME="${task}" \
      TRIALS_PER_TASK="${TRIALS_PER_TASK}" \
      SEED="${seed}" \
      GPUS="${physical_gpus}" \
      AVAILABLE_GPUS="${available_gpus}" \
      MUJOCO_EGL_DEVICE_ID="${physical_gpus%%,*}" \
      NUM_QUERIES_BEST_OF_N="${best_of_n}" \
      USE_PARALLEL_INFERENCE="${USE_PARALLEL_INFERENCE}" \
      PARALLEL_TIMEOUT="${PARALLEL_TIMEOUT}" \
      SAVE_ROLLOUT_VIDEOS="${SAVE_ROLLOUT_VIDEOS}" \
      SAVE_FUTURE_PREDICTION_VIDEOS="${SAVE_FUTURE_PREDICTION_VIDEOS}" \
      RUN_TAG="${RUN_TAG}" \
      RUN_ID_NOTE="${note}" \
      LOCAL_LOG_DIR="${OUTPUT_DIR}" \
      "${RUN_ONE}"
    ) >"${log_path}" 2>&1
    status=$?
    set -e
    if [[ "${status}" -ne 0 ]]; then
      echo "FAILED group=${group_idx} slot=${slot_idx} task=${task} seed=${seed} exit=${status}" >&2
      record_failure "${group_idx}" "${task}" "${seed}" "${status}" "${log_path}"
    else
      echo "DONE group=${group_idx} slot=${slot_idx} task=${task} seed=${seed}"
    fi
  done
}

if [[ "${DRY_RUN:-false}" == "true" ]]; then
  for idx in "${!GPU_GROUPS[@]}"; do
    group_size=$(awk -F',' '{print NF}' <<<"${GPU_GROUPS[idx]}")
    best_of_n="${NUM_QUERIES_BEST_OF_N:-${group_size}}"
    echo "DRY_RUN group=${idx} slots=${SLOTS_PER_GROUP} physical_gpus=${GPU_GROUPS[idx]} available_gpus=${AVAILABLE_GPU_GROUPS[idx]} best_of_n=${best_of_n}"
  done
  echo "DRY_RUN=true: planned $(wc -l <"${TASK_QUEUE}") task(s)."
  exit 0
fi

declare -a WORKER_PIDS=()
for ((slot = 0; slot < SLOTS_PER_GROUP; slot++)); do
  for idx in "${!GPU_GROUPS[@]}"; do
    run_group_worker "${idx}" "${slot}" &
    WORKER_PIDS+=("$!")
    sleep 1
  done
done

worker_failures=0
for pid in "${WORKER_PIDS[@]}"; do
  if ! wait "${pid}"; then
    worker_failures=$((worker_failures + 1))
  fi
done

task_failures=$(wc -l <"${FAILURES_FILE}")
echo "All partitioned workers finished. worker_failures=${worker_failures} task_failures=${task_failures}"
echo "Logs: ${OUTPUT_DIR}"
if [[ "${worker_failures}" -ne 0 || "${task_failures}" -ne 0 ]]; then
  exit 1
fi

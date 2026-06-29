#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CONFIG="${CONFIG:-cosmos_predict2_2b_480p_robocasa_50_demos_per_task_causal_belief__inference}"
export BELIEF_MODE="${BELIEF_MODE:-online}"
export BELIEF_BUILDER_VERSION="${BELIEF_BUILDER_VERSION:-${COSMOS_BELIEF_BUILDER_VERSION:-v3_intervention}}"
export BELIEF_MAX_TOKENS="${BELIEF_MAX_TOKENS:-8}"
export BELIEF_TOKEN_FEATURE_DIM="${BELIEF_TOKEN_FEATURE_DIM:-64}"
export NUM_QUERIES_BEST_OF_N="${NUM_QUERIES_BEST_OF_N:-1}"
export USE_PARALLEL_INFERENCE="${USE_PARALLEL_INFERENCE:-false}"
export RUN_ID_NOTE="${RUN_ID_NOTE:-robocasa-causal-belief-${BELIEF_MODE}-${BELIEF_BUILDER_VERSION}-seed${SEED:-195}}"

exec "${SCRIPT_DIR}/eval_8gpu.sh" "$@"

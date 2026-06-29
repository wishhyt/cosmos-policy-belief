# RoboCasa Belief V3 Intervention

This branch makes the RoboCasa belief adapter a stronger training signal for
long-horizon tasks. It starts from the RoboCasa Cosmos policy line and keeps the
belief builder causal: no future frames, no current target action chunk, no
success labels, and no demo-length oracle progress.

## What Changed

- `RoboCasaBeliefState` now supports `builder_version=v3_intervention`.
- V3 emits eight typed belief tokens:
  - subgoal posterior and active obligation
  - executed-action memory
  - proprio/contact proxy
  - completion latches
  - stall/recovery state
  - long-horizon risk gate
  - recurrent working memory
  - compact route context
- Train and eval share the same builder version through
  `COSMOS_BELIEF_BUILDER_VERSION` / `BELIEF_BUILDER_VERSION`.
- The dataset can produce real temporal stale belief negatives from the same
  episode, for example `stale_t16`, `stale_t32`, or `stale_t64`.
- Synthetic shuffled/wrong belief tokens are still available as stress tests,
  but they are not the default training negative.
- The model's adapter-state counterfactual loss now works for typed tokens
  (`adapter_state_tokens_negative`), not only legacy `adapter_state_negative`.
- RoboCasa causal-belief config exposes:
  - `COSMOS_ADAPTER_STATE_COUNTERFACTUAL_LOSS_WEIGHT`
  - `COSMOS_ADAPTER_STATE_COUNTERFACTUAL_MARGIN`
  - `COSMOS_ADAPTER_STATE_BEHAVIOR_NEGATIVE_LOSS_WEIGHT`

## Repository Entry Points

The runnable scripts for this branch are checked into the repository under:

```text
scripts/robocasa_belief/
```

File map:

```text
build_causal_belief_manifest.py
  Replays RoboCasa success demos or all_episodes HDF5s with the same online
  belief builder used at eval time.

audit_causal_belief_manifest.py
  Checks shape, mask, causal flags, current-action leakage flags, variants, and
  builder versions before training.

train_v3_intervention_multinode32.sh
  Launches the clean 32-GPU v3 intervention stage from the memfix RoboCasa
  policy. It defaults to frozen DiT, success_only demos, zero-preserve, and
  stale_t32 temporal negatives.

eval_8gpu.sh
  Generic one-task RoboCasa eval wrapper with optional belief tokens.

eval_causal_belief_8gpu.sh
  Belief-specific eval wrapper: defaults to causal-belief config,
  BELIEF_MODE=online, BELIEF_BUILDER_VERSION=v3_intervention, and no best-of-N.

eval_all_tasks_partitioned.sh
  Shared-queue all-task evaluator for running many RoboCasa tasks across GPU
  groups and slots.
```

## Intended Training Signal

The default v3 intervention objective is:

```text
normal policy loss
+ positive-belief weighted action supervision against a zero-belief reference
+ correct-vs-stale temporal belief counterfactual loss
```

The positive-zero term is not a symmetric contrastive objective because the
zero-belief branch is computed under `torch.no_grad()`. Treat it as additional
weighted supervision for high-utility belief states. The cleaner intervention
evidence should come from online/zero/stale/shuffled eval ablations and the
temporal counterfactual metrics.

The important metric checks are:

```text
adapter_state_positive_zero_loss
adapter_state_positive_zero_action_improvement
adapter_state_counterfactual_loss
adapter_state_counterfactual_positive_action_loss
adapter_state_counterfactual_negative_action_loss
adapter_state_counterfactual_valid_rate
```

If `adapter_state_counterfactual_loss` is missing, the wrong-belief path is not
active.

## Training Command

Default 32-GPU launch:

```bash
cd /mnt/share/codes/kimi/hyt/long_horizon/external_repos/cosmos-policy

NNODES=4 \
NPROC_PER_NODE=8 \
MASTER_PORT=12349 \
MANIFEST_REBUILD=false \
./scripts/robocasa_belief/train_v3_intervention_multinode32.sh
```

Current clean-stage defaults:

```text
checkpoint: RoboCasa memfix iter_000041000
builder: v3_intervention
data: success_only demos only
negative: stale_t32 same-episode temporal belief
zero preserve: true
per-GPU batch: 16
global batch: 512 on 32 GPUs
lr: 2e-5
save interval: 500 iterations
max iterations: 3000
positive-zero loss: 0.12, margin 0.003
counterfactual temporal loss: 0.20, margin 0.006
action loss multiplier: 1
DiT freeze: true
belief retrieval queries: 10
```

The older full-finetune + rollout setting is an optional second stage, not the
default method claim. If using all_episodes rollouts, avoid blindly applying BC
action loss to failure trajectories.

## Evaluation Commands

One-task smoke:

```bash
cd /mnt/share/codes/kimi/hyt/long_horizon/external_repos/cosmos-policy

CKPT_PATH=/path/to/checkpoints/iter_000001000 \
TASK_NAME=CoffeeServeMug \
TRIALS_PER_TASK=10 \
GPUS=0 \
NUM_QUERIES_BEST_OF_N=1 \
SAVE_ROLLOUT_VIDEOS=False \
./scripts/robocasa_belief/eval_causal_belief_8gpu.sh
```

All-task eval without video:

```bash
cd /mnt/share/codes/kimi/hyt/long_horizon/external_repos/cosmos-policy

CKPT_PATH=/path/to/checkpoints/iter_000001000 \
GPUS=0,1,2,3,4,5,6,7 \
GPUS_PER_TASK=1 \
SLOTS_PER_GROUP=8 \
NUM_QUERIES_BEST_OF_N=1 \
SEEDS="195" \
TRIALS_PER_TASK=50 \
SAVE_ROLLOUT_VIDEOS=False \
SAVE_FUTURE_PREDICTION_VIDEOS=False \
./scripts/robocasa_belief/eval_all_tasks_partitioned.sh
```

Video eval should use fewer slots because MuJoCo offscreen rendering can fail
under heavy per-GPU concurrency:

```bash
SLOTS_PER_GROUP=2
SAVE_ROLLOUT_VIDEOS=True
SAVE_FUTURE_PREDICTION_VIDEOS=False
```

Useful ablations:

```bash
BELIEF_MODE=online
BELIEF_MODE=zero
BELIEF_MODE=shuffled
BELIEF_MODE=task_static_only
BELIEF_MODE=progress_only
BELIEF_MODE=action_history_only
BELIEF_MODE=proprio_only
BELIEF_MODE=recurrent_only
```

`BELIEF_MODE=task_only` is kept as an alias for `task_static_only` for backward
compatibility.

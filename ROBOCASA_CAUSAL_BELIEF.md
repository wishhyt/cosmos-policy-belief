# RoboCasa Causal Belief

This branch adds a causal belief interface for finetuning and evaluating
Cosmos-Policy-RoboCasa-Predict2-2B on long-horizon RoboCasa tasks.

## Goal

The base RoboCasa Cosmos policy is already strong. The goal of this fork is not
to add more task text. Instead, it provides a compact online state summary that
can track progress, action history, proprio motion, and recovery/staleness:

```text
RoboCasaBeliefState
-> adapter_state_tokens [8,64]
-> gated pcmb_crossattn
-> action / future-state / value prediction
```

## Causal Input Contract

At environment step `t`, belief may use:

```text
task description
observations up to t
proprio up to t
actions executed before t
time/task prior
previous belief state
```

It must not use:

```text
current target action chunk a[t:t+H]
future RGB/proprio
future success labels
evaluator success predicate
simulator hidden object state
manual StageSpec oracle
```

## Token Contract

`RoboCasaBeliefState` emits `[8,64]` tokens. The conservative v1 deterministic
builder uses seven active tokens and leaves one reserved token:

```text
token 0: recurrent summary
token 1: phase posterior
token 2: executed action history
token 3: proprio/contact/motion proxy
token 4: stale/recovery proxy
token 5: uncertainty/gate context
token 6: static task context
token 7: reserved
```

The v1 builder is intentionally auditable. It is a first-stage online belief,
not a learned object-state estimator.

The aggressive branch documented in
[ROBOCASA_BELIEF_V3_INTERVENTION.md](ROBOCASA_BELIEF_V3_INTERVENTION.md)
keeps the same causal input contract but uses all eight tokens for
long-horizon subgoal state, completion latches, stall/recovery, late-task risk,
and wrong-belief intervention training.

## Important Files

```text
cosmos_policy/experiments/robot/robocasa/robocasa_belief_state.py
cosmos_policy/datasets/robocasa_dataset.py
cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py
cosmos_policy/experiments/robot/cosmos_utils.py
cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py
cosmos_policy/models/policy_text2world_model.py
cosmos_policy/models/policy_video2world_model.py
```

## Experiment Config

Use the RoboCasa causal-belief config:

```text
cosmos_predict2_2b_480p_robocasa_50_demos_per_task_causal_belief
```

The inference/eval path uses the same RoboCasa eval script with:

```text
belief_mode=online
```

Useful eval ablations:

```text
belief_mode=none
belief_mode=zero
belief_mode=online
belief_mode=shuffled
belief_mode=task_static_only
belief_mode=progress_only
belief_mode=action_history_only
belief_mode=proprio_only
belief_mode=recurrent_only
```

`online` should outperform `none` / strict `zero` for the belief to be useful.
`shuffled` is kept as a stress test; the cleaner training negative for the v3
branch is same-episode stale belief, for example `stale_t32`.

## Repository Run Scripts

The cluster/local launch scripts for the current RoboCasa belief line live in:

```text
scripts/robocasa_belief/build_causal_belief_manifest.py
scripts/robocasa_belief/audit_causal_belief_manifest.py
scripts/robocasa_belief/train_v3_intervention_multinode32.sh
scripts/robocasa_belief/eval_causal_belief_8gpu.sh
scripts/robocasa_belief/eval_all_tasks_partitioned.sh
```

## Key Environment Flags

```bash
COSMOS_ADAPTER_STATE_USE_TYPED_TOKENS=true
COSMOS_ADAPTER_STATE_MAX_TOKENS=8
COSMOS_ADAPTER_STATE_TOKEN_FEATURE_DIM=64
COSMOS_ADAPTER_STATE_INJECTION_MODE=pcmb_crossattn
COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_ENABLED=true
COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_DIM=2048
COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_RETRIEVAL_NUM_QUERIES=8
COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_RETRIEVAL_GATE_INIT=0.05
COSMOS_ADAPTER_STATE_BELIEF_CROSSATTN_INCLUDE_RAW_TOKENS=true
COSMOS_ADAPTER_STATE_FREEZE_DIT=true
COSMOS_ADAPTER_STATE_DIT_TRAINABLE_PATTERNS=belief_cross_attn,layer_norm_belief_attn,belief_cross_gate
COSMOS_ADAPTER_STATE_ZERO_PRESERVE=true
COSMOS_ADAPTER_STATE_POSITIVE_ZERO_LOSS_WEIGHT=0.12
COSMOS_ADAPTER_STATE_POSITIVE_ZERO_MARGIN=0.003
COSMOS_ADAPTER_STATE_COUNTERFACTUAL_LOSS_WEIGHT=0.20
COSMOS_ADAPTER_STATE_COUNTERFACTUAL_MARGIN=0.006
COSMOS_MEMORY_FRAME_VARIANT=online
COSMOS_MEMORY_FRAME_NEGATIVE_VARIANT=stale_t32
COSMOS_MEMORY_FRAME_MISSING_POLICY=error
```

These values document the current clean frozen-DiT belief-adapter stage:
success-only demos, strict zero preservation, and temporal stale negatives from
the same episode. The older full-DiT finetune plus all-episodes rollout recipe
is treated as a later adaptation stage, not the default method claim.

## Current Limitation

The current belief provides causal progress/action/proprio/staleness signals,
but it is not yet a visual object-state belief. The positive-zero term is also
not a symmetric contrastive proof because the zero branch is evaluated under
`torch.no_grad()`; it is best read as positive-belief weighted action
supervision. For long-horizon completion, the next stage should strengthen the
objective:

```text
online belief vs none / strict zero eval
correct belief vs same-episode stale temporal belief
action + future proprio + value belief gains
late-task and recovery-weighted action loss
partial policy adaptation after belief ablations separate
```

This is why the branch is documented as a causal-belief mainline rather than a
finished leaderboard solution.

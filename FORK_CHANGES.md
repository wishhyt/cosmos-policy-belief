# Fork Changes

This branch is not a clean mirror of upstream Cosmos Policy. It is a RoboCasa
causal-belief research fork based on upstream commit:

```text
18a2acc Update README.md: Add arxiv link and BibTeX
```

Current mainline commit:

```text
d1f4095 Add RoboCasa causal belief mainline
```

Current aggressive branch:

```text
robocasa-belief-v3-intervention
```

## Review The Diff

Useful commands:

```bash
git diff 18a2acc..robocasa-causal-belief-mainline --stat
git diff 18a2acc..robocasa-causal-belief-mainline --name-only
```

## Main Contribution

The active contribution is a causal belief interface for RoboCasa:

```text
online RoboCasa state/action/proprio history
-> RoboCasaBeliefState
-> adapter_state_tokens [8,64]
-> model-side belief cross-attention
-> RoboCasa policy action/future/value prediction
```

The belief is deliberately not written into the T5 task prompt. It enters the
policy through adapter-state tokens so that train/eval can ablate `online`,
strict `zero`, synthetic `shuffled`, `task_static_only`, `progress_only`,
`action_history_only`, `proprio_only`, and `recurrent_only` belief modes.

## File Map

### RoboCasa data and eval

```text
cosmos_policy/datasets/robocasa_dataset.py
```

Adds loading for `adapter_state_tokens` manifests keyed by
`hdf5_path | demo_key | frame_start`, plus sample weights and positive-zero
weights.

```text
cosmos_policy/experiments/robot/robocasa/robocasa_belief_state.py
```

Implements the deterministic causal online belief builder used by both manifest
replay and closed-loop eval.

```text
cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py
```

Adds online belief construction and passes `adapter_state_tokens` into
`get_action` during RoboCasa evaluation.

### Model-side belief injection

```text
cosmos_policy/models/policy_text2world_model.py
cosmos_policy/models/policy_video2world_model.py
cosmos_policy/conditioner.py
cosmos_policy/_src/predict2/conditioner.py
cosmos_policy/_src/predict2/networks/minimal_v4_dit.py
cosmos_policy/_src/predict2/networks/minimal_v1_lvg_dit.py
```

Adds adapter-state conditioning paths, typed token projection, gated belief
cross-attention, positive-belief weighted action supervision, temporal stale
counterfactual loss support, and supporting condition fields.

### Config and training support

```text
cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py
```

Adds RoboCasa causal-belief experiment configs and env-driven adapter-state
settings.

```text
cosmos_policy/experiments/robot/cosmos_utils.py
```

Allows inference-time `adapter_state_tokens` and token masks to be passed into
the policy.

```text
cosmos_policy/_src/predict2/callbacks/jsonl_metrics.py
cosmos_policy/_src/predict2/configs/video2world/defaults/callbacks.py
cosmos_policy/trainer.py
cosmos_policy/scripts/train.py
```

Adds JSONL metrics and training/logging support used by long-running cluster
jobs.

### RoboCasa belief run scripts

```text
scripts/robocasa_belief/build_causal_belief_manifest.py
scripts/robocasa_belief/audit_causal_belief_manifest.py
scripts/robocasa_belief/train_v3_intervention_multinode32.sh
scripts/robocasa_belief/eval_8gpu.sh
scripts/robocasa_belief/eval_causal_belief_8gpu.sh
scripts/robocasa_belief/eval_all_tasks_partitioned.sh
```

These scripts are the repository-local entry points for the v3 branch. They
build causal belief manifests, audit shape/causality, launch the aggressive
v3 intervention training job, and run single-task or all-task RoboCasa evals.
The default v3 script now uses the clean first-stage protocol: zero-preserve
enabled, frozen DiT, success_only demos, and same-episode `stale_t32` temporal
belief negatives. Synthetic shuffled negatives remain available for stress-test
ablations, but are not the default training negative.

### Shared memory-interface utilities

```text
cosmos_policy/models/memory_frame_injection.py
cosmos_policy/models/memory_slot_success.py
cosmos_policy/datasets/libero_dataset.py
```

Shared infrastructure from earlier memory-interface experiments. The active
mainline is RoboCasa causal belief; older LIBERO/RoboMemArena/RL variants are
not the default route for this branch.

## Not Included

The repository intentionally does not include:

```text
generated training outputs
RoboCasa datasets
checkpoint files
rollout videos
cluster-local launch logs
```

Those are expected to live on shared storage and are ignored by `.gitignore`.

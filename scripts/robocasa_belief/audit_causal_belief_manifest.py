#!/usr/bin/env python3
"""Audit a RoboCasa causal belief manifest before training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--feature-dim", type=int, default=64)
    parser.add_argument("--allow-teacher", action="store_true")
    parser.add_argument("--report", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = Path(args.manifest)
    if not manifest.exists():
        raise FileNotFoundError(manifest)

    expected_shape = (args.max_tokens, args.feature_dim)
    rows = 0
    bad = []
    noncausal = 0
    current_action_leak = 0
    mask_hist = {}
    pz_positive = 0
    tasks = {}
    variants = {}
    weights = []
    builder_versions = {}
    with manifest.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            rows += 1
            row = json.loads(line)
            tokens = np.asarray(row.get("adapter_state_tokens", row.get("online_tokens")), dtype=np.float32)
            mask = np.asarray(row.get("adapter_state_token_mask", row.get("online_token_mask")), dtype=np.float32)
            if tokens.shape != expected_shape:
                bad.append(f"line {line_no}: tokens shape {tokens.shape} != {expected_shape}")
            if mask.shape != (args.max_tokens,):
                bad.append(f"line {line_no}: mask shape {mask.shape} != {(args.max_tokens,)}")
            active = int(mask.sum()) if mask.size else 0
            mask_hist[str(active)] = mask_hist.get(str(active), 0) + 1
            if not bool(row.get("causal", False)):
                noncausal += 1
            if bool(row.get("uses_current_action_chunk", False)):
                current_action_leak += 1
            if (not args.allow_teacher) and row.get("teacher_tokens") is not None:
                bad.append(f"line {line_no}: teacher_tokens present in online manifest")
            pz_weight = float(row.get("adapter_state_positive_zero_weight", 0.0))
            if pz_weight > 0:
                pz_positive += 1
            weights.append(float(row.get("belief_utility_weight", row.get("sample_weight", 1.0))))
            task = str(row.get("task_name", ""))
            tasks[task] = tasks.get(task, 0) + 1
            variant = str(row.get("memory_variant", ""))
            variants[variant] = variants.get(variant, 0) + 1
            builder_version = str(row.get("belief_builder_version", ""))
            builder_versions[builder_version] = builder_versions.get(builder_version, 0) + 1

    if noncausal:
        bad.append(f"{noncausal} rows have causal=false/missing")
    if current_action_leak:
        bad.append(f"{current_action_leak} rows have uses_current_action_chunk=true")

    report = {
        "manifest": str(manifest),
        "num_rows": rows,
        "expected_shape": expected_shape,
        "num_errors": len(bad),
        "errors": bad[:50],
        "mask_hist": mask_hist,
        "variants": variants,
        "builder_versions": builder_versions,
        "pz_positive_rows": pz_positive,
        "pz_positive_rate": (pz_positive / rows) if rows else 0.0,
        "belief_utility_weight_mean": float(np.mean(weights)) if weights else 0.0,
        "belief_utility_weight_max": float(np.max(weights)) if weights else 0.0,
        "task_counts": tasks,
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

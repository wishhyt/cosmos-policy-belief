#!/usr/bin/env python3
"""Build causal RoboCasa belief tokens by replaying demos or rollout HDF5s.

The replay uses the same `RoboCasaBeliefState` class as online eval. It never
uses future observations, success labels, demo-length progress, or the current
target action chunk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cosmos_policy.experiments.robot.robocasa.robocasa_belief_state import replay_episode_tokens  # noqa: E402


def get_hdf5_files(data_dir: Path) -> list[Path]:
    return sorted(path for path in data_dir.rglob("*.hdf5") if path.is_file())


def sorted_demo_keys(handle: h5py.File) -> list[str]:
    keys = list(handle["data"].keys())
    return sorted(keys, key=lambda key: int(key.split("_")[1]) if "_" in key else key)


def path_task_parts(hdf5_path: Path, data_dir: Path) -> tuple[str, str]:
    try:
        rel = hdf5_path.relative_to(data_dir)
        parts = rel.parts
        if len(parts) >= 3 and parts[1].count("-") == 2:
            return "all_episodes", parts[0]
        if len(parts) >= 2:
            return parts[0], parts[1]
    except ValueError:
        pass
    parts = hdf5_path.parts
    if len(parts) >= 4:
        return parts[-4], parts[-3]
    return "", ""


def json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return np.round(value.astype(np.float32, copy=False), 5).tolist()
    if isinstance(value, (np.floating, np.integer)):
        return round(float(value), 5)
    if isinstance(value, dict):
        return {key: json_ready(val) for key, val in value.items()}
    if isinstance(value, list):
        return [json_ready(val) for val in value]
    return value


def iter_hdf5_episodes(handle: h5py.File, action_dim: int):
    if "data" in handle:
        for demo_key in sorted_demo_keys(handle):
            demo = handle[f"data/{demo_key}"]
            command = str(demo.attrs.get("task_description", ""))
            actions = demo["actions"][:, :action_dim].astype(np.float32)
            proprio = demo["robot_states"][:].astype(np.float32)
            yield demo_key, command, actions, proprio, "demo_group"
        return

    if "actions" in handle and "proprio" in handle:
        command = str(handle.attrs.get("task_description", ""))
        actions = handle["actions"][:, :action_dim].astype(np.float32)
        proprio = handle["proprio"][:].astype(np.float32)
        yield "", command, actions, proprio, "rollout_top_level"
        return

    raise KeyError("Unsupported RoboCasa HDF5 layout: expected data/* demos or top-level actions/proprio rollout")


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    manifest_path = Path(args.manifest_path).resolve() if args.manifest_path else output_dir / "belief_manifest.jsonl"
    stats_path = output_dir / "belief_stats.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    hdf5_files = get_hdf5_files(data_dir)
    if args.max_files is not None:
        hdf5_files = hdf5_files[: args.max_files]
    if not hdf5_files:
        raise FileNotFoundError(f"No .hdf5 files found under {data_dir}")

    total_rows = 0
    total_manifest_records = 0
    total_episodes = 0
    weight_hist: dict[str, int] = {}
    task_counts: dict[str, int] = {}
    layout_counts: dict[str, int] = {}
    with manifest_path.open("w", encoding="utf-8") as out:
        for hdf5_path in hdf5_files:
            task_family, task_name = path_task_parts(hdf5_path, data_dir)
            with h5py.File(hdf5_path, "r") as handle:
                for demo_key, command, actions, proprio, layout in iter_hdf5_episodes(handle, args.action_dim):
                    layout_counts[layout] = layout_counts.get(layout, 0) + 1
                    rows = replay_episode_tokens(
                        task_description=command,
                        task_name=task_name,
                        proprio=proprio,
                        actions=actions,
                        max_tokens=args.max_tokens,
                        feature_dim=args.feature_dim,
                        builder_version=args.builder_version,
                    )
                    total_episodes += 1
                    for row in rows:
                        frame_start = int(row["frame_start"])
                        if args.stride > 1 and frame_start % args.stride != 0:
                            continue
                        record = {
                            "schema_version": f"robocasa_causal_belief_{args.builder_version}",
                            "belief_builder_version": args.builder_version,
                            "memory_variant": args.memory_variant,
                            "hdf5_path": str(hdf5_path),
                            "demo_key": demo_key,
                            "frame_start": frame_start,
                            "command": command,
                            "task_family": task_family,
                            "task_name": task_name,
                            "adapter_state_tokens": row["adapter_state_tokens"],
                            "adapter_state_token_mask": row["adapter_state_token_mask"],
                            "sample_weight": 1.0,
                            "belief_utility_weight": row["belief_utility_weight"],
                            "adapter_state_positive_zero_weight": row["adapter_state_positive_zero_weight"],
                            "causal": True,
                            "uses_current_action_chunk": False,
                            "debug": row["debug"],
                            "key": {
                                "hdf5_path": str(hdf5_path),
                                "demo_key": demo_key,
                                "frame_start": frame_start,
                            },
                        }
                        out.write(json.dumps(json_ready(record), separators=(",", ":"), sort_keys=True) + "\n")
                        total_manifest_records += 1
                        if args.write_negative_records:
                            negative_record = dict(record)
                            negative_record["memory_variant"] = args.negative_memory_variant
                            negative_record["adapter_state_tokens"] = row["adapter_state_tokens_negative"]
                            negative_record["adapter_state_token_mask"] = row["adapter_state_token_mask_negative"]
                            negative_record["sample_weight"] = 1.0
                            negative_record["belief_utility_weight"] = 0.0
                            negative_record["adapter_state_positive_zero_weight"] = 0.0
                            negative_record["debug"] = {
                                "builder_version": args.builder_version,
                                "negative_from": args.memory_variant,
                                "negative_variant": args.negative_memory_variant,
                            }
                            out.write(
                                json.dumps(json_ready(negative_record), separators=(",", ":"), sort_keys=True)
                                + "\n"
                            )
                            total_manifest_records += 1
                        total_rows += 1
                        weight_bucket = f"{float(record['belief_utility_weight']):.1f}"
                        weight_hist[weight_bucket] = weight_hist.get(weight_bucket, 0) + 1
                        task_counts[task_name] = task_counts.get(task_name, 0) + 1
                        if args.max_records is not None and total_rows >= args.max_records:
                            break
                    if args.max_records is not None and total_rows >= args.max_records:
                        break
            if args.max_records is not None and total_rows >= args.max_records:
                break

    stats = {
        "schema_version": f"robocasa_causal_belief_{args.builder_version}",
        "belief_builder_version": args.builder_version,
        "data_dir": str(data_dir),
        "manifest_path": str(manifest_path),
        "num_files": len(hdf5_files),
        "num_episodes_seen": total_episodes,
        "num_rows": total_rows,
        "num_manifest_records": total_manifest_records,
        "max_tokens": args.max_tokens,
        "feature_dim": args.feature_dim,
        "stride": args.stride,
        "weight_hist": weight_hist,
        "task_counts": task_counts,
        "layout_counts": layout_counts,
        "causal": True,
        "uses_current_action_chunk": False,
        "write_negative_records": bool(args.write_negative_records),
        "negative_memory_variant": args.negative_memory_variant,
    }
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default="/mnt/share/datasets/RoboCasa-Cosmos-Policy/success_only",
        help="RoboCasa success_only or all_episodes directory.",
    )
    parser.add_argument("--output-dir", default="generated/robocasa_causal_belief_v3_intervention_50demos")
    parser.add_argument("--manifest-path", default="")
    parser.add_argument("--memory-variant", default="online")
    parser.add_argument("--builder-version", default=os.environ.get("COSMOS_BELIEF_BUILDER_VERSION", "v3_intervention"))
    parser.add_argument("--write-negative-records", action="store_true")
    parser.add_argument("--negative-memory-variant", default="shuffled")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--feature-dim", type=int, default=64)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--max-records", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = build_manifest(args)
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

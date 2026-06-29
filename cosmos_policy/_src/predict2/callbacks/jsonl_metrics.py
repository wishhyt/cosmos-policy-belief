# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank-0 JSONL training metrics for local Cosmos Policy runs."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from cosmos_policy._src.imaginaire.model import ImaginaireModel
from cosmos_policy._src.imaginaire.utils import distributed, log
from cosmos_policy._src.imaginaire.utils.callback import Callback


def _as_number(value: Any) -> float | int | None:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().float().cpu().item()
    elif not isinstance(value, (float, int)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class JsonlMetricsCallback(Callback):
    """Append compact training metrics to local JSONL files.

    Files are written on rank 0 under:
      - metrics/train_metrics.jsonl
      - metrics/latest_metrics.json
      - metrics/checkpoints.jsonl

    Override the JSONL path with COSMOS_TRAIN_METRICS_PATH if needed.
    """

    def __init__(self, every_n: int | str = "${trainer.logging_iter}") -> None:
        self.every_n = int(every_n) if str(every_n).isdigit() else 1
        self._metrics_path: Path | None = None
        self._latest_path: Path | None = None
        self._checkpoint_path: Path | None = None
        self._last_log_time: float | None = None
        self._last_log_iter: int | None = None
        self._last_lr: float | None = None
        self._loss_ema: float | None = None
        self._latest_record: dict[str, Any] = {}
        self._last_train_step_record: dict[str, Any] | None = None
        self._latest_checkpoint: dict[str, Any] | None = None

    def _write_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()

    def _write_latest(self) -> None:
        if self._latest_path is None:
            return
        payload = dict(self._latest_record)
        if self._latest_checkpoint is not None:
            payload["latest_checkpoint"] = self._latest_checkpoint
        self._latest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    @distributed.rank0_only
    def on_train_start(self, model: ImaginaireModel, iteration: int = 0) -> None:
        metrics_path = os.environ.get("COSMOS_TRAIN_METRICS_PATH")
        if metrics_path:
            self._metrics_path = Path(metrics_path)
            metrics_dir = self._metrics_path.parent
        else:
            metrics_dir = Path(self.config.job.path_local) / "metrics"
            self._metrics_path = metrics_dir / "train_metrics.jsonl"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        self._latest_path = metrics_dir / "latest_metrics.json"
        self._checkpoint_path = metrics_dir / "checkpoints.jsonl"
        self._last_log_time = time.time()
        self._last_log_iter = int(iteration)
        self._latest_record = {
            "event": "train_start",
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "iteration": int(iteration),
            "job_path_local": self.config.job.path_local,
            "max_iter": int(self.config.trainer.max_iter),
            "batch_size_per_rank": int(self.config.dataloader_train.batch_size),
            "grad_accum_iter": int(self.config.trainer.grad_accum_iter),
            "world_size": int(distributed.get_world_size()),
            "global_batch_size": int(self.config.dataloader_train.batch_size)
            * int(self.config.trainer.grad_accum_iter)
            * int(distributed.get_world_size()),
            "metrics_path": str(self._metrics_path),
        }
        self._write_jsonl(self._metrics_path, self._latest_record)
        self._write_latest()
        log.info(f"Writing local training metrics to {self._metrics_path}")

    @distributed.rank0_only
    def on_before_optimizer_step(
        self,
        model_ddp,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        lrs = scheduler.get_last_lr()
        self._last_lr = float(lrs[0]) if lrs else None

    @distributed.rank0_only
    def on_training_step_end(
        self,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self._metrics_path is None:
            return
        if iteration % max(1, int(self.config.trainer.logging_iter)) != 0:
            return
        now = time.time()
        previous_time = self._last_log_time or now
        previous_iter = self._last_log_iter if self._last_log_iter is not None else int(iteration)
        iter_delta = max(1, int(iteration) - int(previous_iter))
        elapsed = max(1e-9, now - previous_time)
        seconds_per_iter = elapsed / iter_delta
        batch_size = int(self.config.dataloader_train.batch_size)
        grad_accum_iter = int(self.config.trainer.grad_accum_iter)
        world_size = int(distributed.get_world_size())
        global_batch_size = batch_size * grad_accum_iter * world_size
        samples_per_sec = global_batch_size * iter_delta / elapsed
        loss_value = float(loss.detach().float().cpu().item())
        self._loss_ema = loss_value if self._loss_ema is None else 0.98 * self._loss_ema + 0.02 * loss_value

        scalar_metrics = {}
        for key, value in output_batch.items():
            number = _as_number(value)
            if number is not None:
                scalar_metrics[str(key)] = number

        convergence = {
            "action_mse": scalar_metrics.get("demo_sample_action_mse_loss")
            or scalar_metrics.get("all_samples_action_mse_loss"),
            "action_l1": scalar_metrics.get("demo_sample_action_l1_loss")
            or scalar_metrics.get("all_samples_action_l1_loss"),
            "value_mse": scalar_metrics.get("demo_sample_value_mse_loss")
            or scalar_metrics.get("all_samples_value_mse_loss"),
            "memory_counterfactual_loss": scalar_metrics.get("memory_counterfactual_loss"),
            "memory_counterfactual_positive_action_loss": scalar_metrics.get(
                "memory_counterfactual_positive_action_loss"
            ),
            "memory_counterfactual_negative_action_loss": scalar_metrics.get(
                "memory_counterfactual_negative_action_loss"
            ),
            "adapter_state_behavior_negative_loss": scalar_metrics.get(
                "adapter_state_behavior_negative_loss"
            ),
            "adapter_state_behavior_negative_action_mse": scalar_metrics.get(
                "adapter_state_behavior_negative_action_mse_loss"
            ),
            "adapter_state_behavior_negative_valid_rate": scalar_metrics.get(
                "adapter_state_behavior_negative_valid_rate"
            ),
            "slot_success_loss": scalar_metrics.get("memory_slot_success_loss"),
            "slot_success_accuracy": scalar_metrics.get("memory_slot_success_accuracy"),
            "slot_success_mean_prob": scalar_metrics.get("memory_slot_success_mean_prob"),
            "slot_success_positive_rate": scalar_metrics.get("memory_slot_success_positive_rate"),
        }
        convergence = {key: value for key, value in convergence.items() if value is not None}

        record = {
            "event": "train_step",
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "iteration": int(iteration),
            "max_iter": int(self.config.trainer.max_iter),
            "loss": loss_value,
            "loss_ema_0p98": self._loss_ema,
            "seconds_per_iter": seconds_per_iter,
            "samples_per_sec": samples_per_sec,
            "batch_size_per_rank": batch_size,
            "grad_accum_iter": grad_accum_iter,
            "world_size": world_size,
            "global_batch_size": global_batch_size,
            "lr": self._last_lr,
            "convergence": convergence,
            "metrics": scalar_metrics,
        }
        self._write_jsonl(self._metrics_path, record)
        self._latest_record = record
        self._last_train_step_record = record
        self._write_latest()
        self._last_log_time = now
        self._last_log_iter = int(iteration)

    @distributed.rank0_only
    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None:
        if self._checkpoint_path is None:
            return
        checkpoint_dir = Path(self.config.job.path_local) / "checkpoints" / f"iter_{int(iteration):09d}"
        record = {
            "event": "checkpoint_saved",
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "iteration": int(iteration),
            "elapsed_sec": float(elapsed_time),
            "checkpoint_dir": str(checkpoint_dir),
            "model_dir": str(checkpoint_dir / "model"),
        }
        self._latest_checkpoint = record
        self._write_jsonl(self._checkpoint_path, record)
        self._write_latest()

    @distributed.rank0_only
    def on_train_end(self, model: ImaginaireModel, iteration: int = 0) -> None:
        if self._metrics_path is None:
            return
        record = {
            "event": "train_end",
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "iteration": int(iteration),
            "job_path_local": self.config.job.path_local,
        }
        self._write_jsonl(self._metrics_path, record)
        if self._last_train_step_record is not None:
            self._latest_record = dict(self._last_train_step_record)
            self._latest_record["train_status"] = record
        else:
            self._latest_record = record
        self._write_latest()

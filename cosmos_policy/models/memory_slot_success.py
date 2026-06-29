"""Lightweight slot-success helpers for memory-conditioned WAM training.

The authoritative persistent state is maintained outside the WAM. These helpers
only support an auxiliary state-proposal target: whether the current generated
chunk is expected to complete the active postcondition.
"""

from __future__ import annotations

from typing import Any

import torch


def slot_success_label_from_manifest_row(row: dict[str, Any]) -> float:
    """Return the verifier-style binary label stored or implied by a manifest row."""

    if "slot_success_label" in row:
        return float(row["slot_success_label"])
    status = str(row.get("event_status") or "").lower()
    return float(bool(row.get("state_changed")) or status == "complete")


def latent_frame_stats(latents: torch.Tensor, frame_indices: torch.Tensor) -> torch.Tensor:
    """Gather per-sample latent frame mean/std features.

    Args:
        latents: Tensor of shape ``[B, C, T, H, W]``.
        frame_indices: Tensor of shape ``[B]``. ``-1`` means the frame is absent
            and yields zero features.
    """

    if latents.ndim != 5:
        raise ValueError(f"Expected [B,C,T,H,W] latents, got shape {tuple(latents.shape)}")
    if frame_indices.ndim != 1 or frame_indices.shape[0] != latents.shape[0]:
        raise ValueError(
            f"Expected frame_indices shape [B={latents.shape[0]}], got {tuple(frame_indices.shape)}"
        )

    frame_indices = frame_indices.to(device=latents.device, dtype=torch.long)
    valid = frame_indices != -1
    safe_indices = frame_indices.clamp(min=0)
    batch_indices = torch.arange(latents.shape[0], device=latents.device)
    frames = latents[batch_indices, :, safe_indices, :, :]
    frames = torch.where(valid.view(-1, 1, 1, 1), frames, torch.zeros_like(frames))
    mean = frames.mean(dim=(2, 3))
    std = frames.std(dim=(2, 3), unbiased=False)
    return torch.cat([mean, std], dim=1)


def slot_success_features_from_batch(model_pred_x0: torch.Tensor, data_batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Build compact features for a WAM auxiliary slot-success head.

    Features come from denoised WAM outputs for action/future/value frames plus
    the input memory frame. This keeps the target a WAM planning proposal rather
    than an authoritative state update.
    """

    frame_keys = (
        "action_latent_idx",
        "future_proprio_latent_idx",
        "future_wrist_image_latent_idx",
        "future_image_latent_idx",
        "value_latent_idx",
    )
    features = []
    for key in frame_keys:
        indices = data_batch.get(key)
        if indices is None:
            indices = torch.full((model_pred_x0.shape[0],), -1, device=model_pred_x0.device, dtype=torch.long)
        features.append(latent_frame_stats(model_pred_x0, indices.to(model_pred_x0.device)))
    memory_frame = data_batch.get("adapter_state_tokens")
    if memory_frame is None:
        memory_frame = data_batch.get("memory_frame")
    if memory_frame is None:
        memory_frame = data_batch.get("adapter_state")
    if memory_frame is not None:
        features.append(
            memory_frame.to(device=model_pred_x0.device, dtype=model_pred_x0.dtype).reshape(
                model_pred_x0.shape[0], -1
            )
        )
    return torch.cat(features, dim=1)


def _unwrap_model(model: Any) -> Any:
    return getattr(model, "module", model)


def memory_slot_success_probability_from_latents(
    model: Any,
    model_pred_x0: torch.Tensor,
    data_batch: dict[str, torch.Tensor],
) -> torch.Tensor | None:
    """Return WAM slot-success probabilities when the auxiliary head exists.

    The output is a planning/state-proposal signal only. It is intentionally
    separate from authoritative P_t updates, which live in the external
    VLMStateMaintainer.
    """

    head = getattr(_unwrap_model(model), "memory_slot_success_head", None)
    if head is None:
        return None
    features = slot_success_features_from_batch(model_pred_x0, data_batch)
    try:
        dtype = next(head.parameters()).dtype
    except StopIteration:
        dtype = features.dtype
    logits = head(features.to(dtype=dtype)).reshape(-1)
    return torch.sigmoid(logits)

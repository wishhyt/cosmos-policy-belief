# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight memory-frame latent injection utilities."""

from __future__ import annotations

import torch


def replace_latent_with_memory_frame(
    x0: torch.Tensor, memory_frame: torch.Tensor, memory_frame_indices: torch.Tensor
) -> torch.Tensor:
    """Replace selected latent temporal slots with fixed-dimensional memory vectors.

    The authoritative persistent state lives outside Cosmos Policy. This helper
    only writes the WAM-facing adapter output M_t into a latent frame so the
    diffusion model can condition on it just like it conditions on proprio or
    action latents.
    """

    batch_indices = torch.arange(x0.shape[0], device=x0.device)
    memory_image_latent = x0[batch_indices, :, memory_frame_indices, :, :]
    result = torch.zeros_like(memory_image_latent)

    batch_size, latent_channels, latent_h, latent_w = memory_image_latent.shape
    flat_memory = memory_frame.reshape(batch_size, -1)
    num_memory_elements = flat_memory.shape[1]
    latent_elements = latent_channels * latent_h * latent_w
    assert num_memory_elements <= latent_elements, (
        f"Not enough room in latent tensor for memory frame: {num_memory_elements} elements > {latent_elements}!"
    )

    num_repeats = (latent_elements + num_memory_elements - 1) // num_memory_elements
    repeated_memory = flat_memory.repeat(1, num_repeats)[:, :latent_elements]
    flat_result = result.reshape(batch_size, -1)
    flat_result[:, :] = repeated_memory
    result = flat_result.reshape(batch_size, latent_channels, latent_h, latent_w)

    new_x0 = x0
    new_x0[batch_indices, :, memory_frame_indices, :, :] = result
    return new_x0

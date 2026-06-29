# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Cosmos Policy Diffusion Model - extends Text2WorldModel with policy-specific functionality.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Any, Dict, Mapping, Optional, Tuple

import attrs
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed._composable.fsdp import fully_shard
from torch.distributed._tensor.api import DTensor
from torch.nn import functional as F
from torch.nn.modules.module import _IncompatibleKeys
from einops import rearrange

from cosmos_policy._src.imaginaire.lazy_config import LazyCall as L
from cosmos_policy._src.imaginaire.lazy_config import LazyDict
from cosmos_policy._src.imaginaire.lazy_config import instantiate as lazy_instantiate
from cosmos_policy._src.imaginaire.modules.res_sampler import COMMON_SOLVER_OPTIONS
from cosmos_policy._src.imaginaire.utils import log, misc
from cosmos_policy._src.imaginaire.utils.context_parallel import broadcast_split_tensor, cat_outputs_cp
from cosmos_policy._src.imaginaire.utils.count_params import count_params
from cosmos_policy._src.predict2.models.text2world_model import (
    DiffusionModel as BaseDiffusionModel,
)
from cosmos_policy._src.predict2.models.text2world_model import (
    Text2WorldModelConfig as BaseText2WorldModelConfig,
)
from cosmos_policy._src.imaginaire.utils.denoise_prediction import DenoisePrediction
from cosmos_policy._src.predict2.utils.dtensor_helper import broadcast_dtensor_model_states
from cosmos_policy._src.predict2.utils.optim_instantiate import get_base_scheduler
from cosmos_policy.conditioner import Text2WorldCondition
from cosmos_policy.models.memory_frame_injection import replace_latent_with_memory_frame
from cosmos_policy.models.memory_slot_success import slot_success_features_from_batch
from cosmos_policy.modules.cosmos_sampler import CosmosPolicySampler
from cosmos_policy.modules.hybrid_edm_sde import HybridEDMSDE


def replace_latent_with_action_chunk(
    x0: torch.Tensor, action_chunk: torch.Tensor, action_indices: torch.Tensor
) -> torch.Tensor:
    """
    Replaces the image latent (at the specified action index) in clean input image latents x0 with the action chunk.

    Example:
    Let's say x0 has shape (B=32, C'=16, T', H'=28, W'=28) and action_chunk has shape (B=32, chunk_size=8, action_dim=7).
    Then, this function will overwrite the (C'=16, H'=28, W'=28) volume at x0[:,:,action_indices,:,:] with the action chunk,
    repeating it as many times as needed to fill the entire volume.

    Args:
        x0 (torch.Tensor): Clean image latents.
        action_chunk (torch.Tensor): Ground-truth action chunk.
        action_indices (torch.Tensor): Batch indices of the image latents to replace.

    Returns:
        torch.Tensor: Modified image latents.
    """
    # Get latent to be replaced
    batch_indices = torch.arange(x0.shape[0], device=x0.device)
    action_image_latent = x0[batch_indices, :, action_indices, :, :]

    # Create a new tensor with the same shape as action_image_latent, filled with zeros
    result = torch.zeros_like(action_image_latent)

    # Get shapes
    batch_size, latent_channels, latent_h, latent_w = action_image_latent.shape

    # Flatten action_chunk (preserving batch dimension)
    flat_action = action_chunk.reshape(batch_size, -1)
    num_action_elements = flat_action.shape[1]

    # Calculate total elements in the target tensor (per batch)
    latent_elements = latent_channels * latent_h * latent_w

    # Check that there is enough room in the target tensor for all the action elements
    assert num_action_elements <= latent_elements, (
        f"Not enough room in the latent tensor for the full action chunk: {num_action_elements} action elements > {latent_elements} latent elements!"
    )

    # Calculate how many times we need to repeat the action tensor
    # The expression below is a concise way of doing ceiling division to get the correct number of repeats
    num_repeats = (latent_elements + num_action_elements - 1) // num_action_elements

    # Repeat the action tensor along dimension 1
    repeated_action = flat_action.repeat(1, num_repeats)

    # Take only what we need to fill the result tensor
    repeated_action = repeated_action[:, :latent_elements]

    # Reshape the target tensor to put all channel and spatial dimensions together
    flat_result = result.reshape(batch_size, -1)

    # Place the action chunk values into the beginning of the flattened result
    flat_result[:, :] = repeated_action

    # Reshape back to original shape
    result = flat_result.reshape(batch_size, latent_channels, latent_h, latent_w)

    # Get final latents tensor
    new_x0 = x0
    new_x0[batch_indices, :, action_indices, :, :] = result

    return new_x0


def replace_latent_with_proprio(x0: torch.Tensor, proprio: torch.Tensor, proprio_indices: torch.Tensor) -> torch.Tensor:
    """
    Replaces the image latent (at the specified proprio index) in clean input image latents x0 with the proprio.

    Example:
    Let's say x0 has shape (B=32, C'=16, T', H'=28, W'=28) and proprio has shape (B=32, proprio_dim=9).
    Then, this function will overwrite the (C'=16, H'=28, W'=28) volume at x0[:,:,proprio_indices,:,:] with the proprio,
    repeating it as many times as needed to fill the entire volume.

    Args:
        x0 (torch.Tensor): Clean image latents.
        proprio (torch.Tensor): Ground-truth proprio.
        proprio_indices (torch.Tensor): Batch indices of the image latents to replace.

    Returns:
        torch.Tensor: Modified image latents.
    """
    # Get latent to be replaced
    batch_indices = torch.arange(x0.shape[0], device=x0.device)
    proprio_image_latent = x0[batch_indices, :, proprio_indices, :, :]

    # Create a new tensor with the same shape as proprio_image_latent, filled with zeros
    result = torch.zeros_like(proprio_image_latent)

    # Get shapes
    batch_size, latent_channels, latent_h, latent_w = proprio_image_latent.shape

    # Get number of proprio elements
    num_proprio_elements = proprio.shape[1]

    # Calculate total elements in the target tensor (per batch)
    latent_elements = latent_channels * latent_h * latent_w

    # Check that there is enough room in the target tensor for all the proprio elements
    assert num_proprio_elements <= latent_elements, (
        f"Not enough room in the latent tensor for the full proprio: {num_proprio_elements} proprio elements > {latent_elements} latent elements!"
    )

    # Calculate how many times we need to repeat the proprio tensor
    # The expression below is a concise way of doing ceiling division to get the correct number of repeats
    num_repeats = (latent_elements + num_proprio_elements - 1) // num_proprio_elements

    # Repeat the proprio tensor along dimension 1
    repeated_proprio = proprio.repeat(1, num_repeats)

    # Take only what we need to fill the result tensor
    repeated_proprio = repeated_proprio[:, :latent_elements]

    # Reshape the target tensor to put all channel and spatial dimensions together
    flat_result = result.reshape(batch_size, -1)

    # Place the proprio values into the beginning of the flattened result
    flat_result[:, :] = repeated_proprio

    # Reshape latent back to original shape
    result = flat_result.reshape(batch_size, latent_channels, latent_h, latent_w)

    # Get final latents tensor
    new_x0 = x0
    new_x0[batch_indices, :, proprio_indices, :, :] = result

    return new_x0


class StateTextPrefixAdapter(nn.Module):
    """Trainable WAM-side adapter from persistent state vector to text-prefix deltas.

    The adapter is intentionally kept outside the FSDP-wrapped DiT ``net``.
    It is called before ``net.forward()``, then its small replicated gradients
    are synchronized manually after backward.
    """

    def __init__(
        self,
        state_dim: int = 36,
        num_prefix_tokens: int = 8,
        token_dim: int = 1024,
        hidden_dim: int = 512,
        gate_init: float = 0.0,
        zero_init_output: bool = False,
        zero_preserve: bool = False,
        zero_preserve_eps: float = 1e-8,
        token_placement: str = "leading",
        use_typed_tokens: bool = False,
        max_state_tokens: int = 32,
        state_token_feature_dim: int = 64,
        state_token_num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.gate_init = float(gate_init)
        self.zero_init_output = bool(zero_init_output)
        self.zero_preserve = bool(zero_preserve)
        self.zero_preserve_eps = float(zero_preserve_eps)
        self.use_typed_tokens = bool(use_typed_tokens)
        self.max_state_tokens = int(max_state_tokens)
        self.state_token_feature_dim = int(state_token_feature_dim)
        self.state_token_num_heads = int(state_token_num_heads)
        if token_placement not in {"leading", "padding"}:
            raise ValueError("token_placement must be 'leading' or 'padding'")
        self.token_placement = token_placement
        self.norm = nn.LayerNorm(self.state_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_prefix_tokens * self.token_dim),
        )
        # Keep this as a single-element vector so optimizer state and DCP
        # checkpoint metadata use ordinary tensor shapes.
        self.gate = nn.Parameter(torch.full((1,), self.gate_init, dtype=torch.float32))
        if self.use_typed_tokens:
            if self.state_token_num_heads <= 0 or self.token_dim % self.state_token_num_heads != 0:
                raise ValueError(
                    "state_token_num_heads must be positive and divide token_dim "
                    f"(got heads={self.state_token_num_heads}, token_dim={self.token_dim})"
                )
            self.state_token_norm = nn.LayerNorm(self.state_token_feature_dim)
            self.state_token_proj = nn.Linear(self.state_token_feature_dim, self.token_dim)
            self.state_queries = nn.Parameter(torch.empty(1, self.num_prefix_tokens, self.token_dim))
            self.state_cross_attn = nn.MultiheadAttention(
                self.token_dim,
                self.state_token_num_heads,
                batch_first=True,
            )
            self.state_token_ff = nn.Sequential(
                nn.LayerNorm(self.token_dim),
                nn.Linear(self.token_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.token_dim),
            )
            self.state_token_out = nn.Linear(self.token_dim, self.token_dim)

    def reset_parameters(self) -> None:
        self.norm.reset_parameters()
        self.mlp[0].reset_parameters()
        self.mlp[-1].reset_parameters()
        if self.zero_init_output:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        with torch.no_grad():
            self.gate.fill_(self.gate_init)
        if self.use_typed_tokens:
            self.state_token_norm.reset_parameters()
            self.state_token_proj.reset_parameters()
            nn.init.normal_(self.state_queries, mean=0.0, std=0.02)
            self.state_cross_attn._reset_parameters()
            self.state_token_ff[0].reset_parameters()
            self.state_token_ff[1].reset_parameters()
            self.state_token_ff[3].reset_parameters()
            self.state_token_out.reset_parameters()
            if self.zero_init_output:
                nn.init.zeros_(self.state_token_out.weight)
                nn.init.zeros_(self.state_token_out.bias)

    def forward(
        self,
        text_embeddings: torch.Tensor,
        adapter_state: torch.Tensor | None = None,
        adapter_state_tokens: torch.Tensor | None = None,
        adapter_state_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_typed_tokens and adapter_state_tokens is not None:
            state_tokens = self._project_typed_tokens(
                text_embeddings,
                adapter_state_tokens,
                adapter_state_token_mask,
            )
            return self._insert_state_tokens(text_embeddings, state_tokens, replace=True)
        if adapter_state is None:
            return text_embeddings
        if adapter_state.ndim == 1:
            adapter_state = adapter_state.unsqueeze(0)
        if adapter_state.shape[-1] != self.state_dim:
            raise ValueError(f"Expected adapter_state dim {self.state_dim}, got {adapter_state.shape[-1]}")
        if text_embeddings.shape[-1] != self.token_dim:
            raise ValueError(f"Expected text token dim {self.token_dim}, got {text_embeddings.shape[-1]}")
        if text_embeddings.shape[1] < self.num_prefix_tokens:
            raise ValueError(f"Need at least {self.num_prefix_tokens} text tokens, got {text_embeddings.shape[1]}")
        state_raw = adapter_state.to(device=text_embeddings.device, dtype=torch.float32)
        state = state_raw.to(dtype=self.norm.weight.dtype)
        if state.shape[0] != text_embeddings.shape[0]:
            if state.shape[0] != 1:
                raise ValueError(
                    f"adapter_state batch {state.shape[0]} does not match text batch {text_embeddings.shape[0]}"
                )
            state = state.expand(text_embeddings.shape[0], -1)
            state_raw = state_raw.expand(text_embeddings.shape[0], -1)
        delta = self.mlp(self.norm(state)).reshape(-1, self.num_prefix_tokens, self.token_dim)
        if self.zero_preserve:
            present = (
                torch.linalg.vector_norm(state_raw, dim=-1, keepdim=True) > self.zero_preserve_eps
            ).to(dtype=delta.dtype)
            delta = delta * present.view(-1, 1, 1)
        delta = (self.gate.to(dtype=delta.dtype) * delta).to(dtype=text_embeddings.dtype)
        return self._insert_state_tokens(text_embeddings, delta, replace=False)

    def _project_typed_tokens(
        self,
        text_embeddings: torch.Tensor,
        adapter_state_tokens: torch.Tensor,
        adapter_state_token_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if adapter_state_tokens.ndim == 2:
            adapter_state_tokens = adapter_state_tokens.unsqueeze(0)
        if adapter_state_tokens.ndim != 3:
            raise ValueError(
                "Expected adapter_state_tokens shape [B,N,F], "
                f"got {tuple(adapter_state_tokens.shape)}"
            )
        if adapter_state_tokens.shape[-1] != self.state_token_feature_dim:
            raise ValueError(
                f"Expected adapter_state_tokens feature dim {self.state_token_feature_dim}, "
                f"got {adapter_state_tokens.shape[-1]}"
            )
        if text_embeddings.shape[-1] != self.token_dim:
            raise ValueError(f"Expected text token dim {self.token_dim}, got {text_embeddings.shape[-1]}")
        if text_embeddings.shape[1] < self.num_prefix_tokens:
            raise ValueError(f"Need at least {self.num_prefix_tokens} text tokens, got {text_embeddings.shape[1]}")

        raw_tokens = adapter_state_tokens.to(device=text_embeddings.device, dtype=torch.float32)
        if raw_tokens.shape[0] != text_embeddings.shape[0]:
            if raw_tokens.shape[0] != 1:
                raise ValueError(
                    f"adapter_state_tokens batch {raw_tokens.shape[0]} does not match text batch "
                    f"{text_embeddings.shape[0]}"
                )
            raw_tokens = raw_tokens.expand(text_embeddings.shape[0], -1, -1)
        if adapter_state_token_mask is None:
            valid = torch.linalg.vector_norm(raw_tokens, dim=-1) > self.zero_preserve_eps
        else:
            valid = adapter_state_token_mask.to(device=text_embeddings.device)
            if valid.ndim == 1:
                valid = valid.unsqueeze(0)
            if valid.shape[0] != text_embeddings.shape[0]:
                if valid.shape[0] != 1:
                    raise ValueError(
                        f"adapter_state_token_mask batch {valid.shape[0]} does not match text batch "
                        f"{text_embeddings.shape[0]}"
                    )
                valid = valid.expand(text_embeddings.shape[0], -1)
            valid = valid.to(dtype=torch.bool)
        token_features = raw_tokens.to(dtype=self.state_token_norm.weight.dtype)
        projected = self.state_token_proj(self.state_token_norm(token_features))
        projected = projected * valid.to(dtype=projected.dtype).unsqueeze(-1)
        queries = self.state_queries.to(device=text_embeddings.device, dtype=projected.dtype).expand(
            text_embeddings.shape[0],
            -1,
            -1,
        )
        attended, _ = self.state_cross_attn(queries, projected, projected, need_weights=False)
        attended = attended + self.state_token_ff(attended)
        delta = self.state_token_out(attended)
        present = valid.any(dim=1, keepdim=True).to(dtype=delta.dtype).view(-1, 1, 1)
        if self.zero_preserve:
            delta = delta * present
        delta = (self.gate.to(dtype=delta.dtype) * delta).to(dtype=text_embeddings.dtype)
        return delta

    def _insert_state_tokens(
        self,
        text_embeddings: torch.Tensor,
        delta: torch.Tensor,
        *,
        replace: bool,
    ) -> torch.Tensor:
        conditioned = text_embeddings.clone()
        if self.token_placement == "leading":
            conditioned[:, : self.num_prefix_tokens, :] = (
                delta if replace else conditioned[:, : self.num_prefix_tokens, :] + delta
            )
        else:
            indices = self._padding_token_indices(text_embeddings)
            scatter_index = indices.unsqueeze(-1).expand(-1, -1, self.token_dim)
            if replace:
                conditioned.scatter_(dim=1, index=scatter_index, src=delta)
            else:
                conditioned.scatter_add_(dim=1, index=scatter_index, src=delta)
        return conditioned

    def _padding_token_indices(self, text_embeddings: torch.Tensor) -> torch.Tensor:
        """Return the first K zero-padding token indices for each sample.

        Cosmos' cached T5 embeddings are length 512, while LIBERO prompts are
        short and the unused positions are exactly zero. Writing state tokens
        into those slots preserves the original text tokens and still exposes
        P/retrieval as cross-attention context.
        """

        batch, seq_len, _ = text_embeddings.shape
        if seq_len < self.num_prefix_tokens:
            raise ValueError(f"Need at least {self.num_prefix_tokens} text tokens, got {seq_len}")
        norms = torch.linalg.vector_norm(text_embeddings.float(), dim=-1)
        padding_mask = norms <= self.zero_preserve_eps
        fallback = torch.arange(
            seq_len - self.num_prefix_tokens,
            seq_len,
            device=text_embeddings.device,
            dtype=torch.long,
        )
        rows = []
        for batch_index in range(batch):
            candidates = torch.nonzero(padding_mask[batch_index], as_tuple=False).flatten()
            if candidates.numel() >= self.num_prefix_tokens:
                rows.append(candidates[: self.num_prefix_tokens])
            else:
                rows.append(fallback)
        return torch.stack(rows, dim=0)


class StateAdaLNModulationAdapter(nn.Module):
    """Encode belief/state tokens into DiT AdaLN-LoRA modulation.

    This is the non-text OVTSF path: belief tokens are not written into T5
    embeddings.  They are pooled by learned queries and projected to an
    additive [B, T, 3D] delta for the DiT blocks' AdaLN-LoRA shift/scale/gate
    path.  Zero tokens produce zero modulation when zero_preserve is enabled.
    """

    def __init__(
        self,
        *,
        model_channels: int,
        hidden_dim: int = 512,
        num_queries: int = 12,
        max_state_tokens: int = 32,
        state_token_feature_dim: int = 64,
        state_token_num_heads: int = 8,
        gate_init: float = 0.0,
        zero_init_output: bool = True,
        zero_preserve: bool = True,
        zero_preserve_eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.model_channels = int(model_channels)
        self.hidden_dim = int(hidden_dim)
        self.num_queries = int(num_queries)
        self.max_state_tokens = int(max_state_tokens)
        self.state_token_feature_dim = int(state_token_feature_dim)
        self.state_token_num_heads = int(state_token_num_heads)
        self.gate_init = float(gate_init)
        self.zero_init_output = bool(zero_init_output)
        self.zero_preserve = bool(zero_preserve)
        self.zero_preserve_eps = float(zero_preserve_eps)
        if self.state_token_num_heads <= 0 or self.hidden_dim % self.state_token_num_heads != 0:
            raise ValueError(
                "state_token_num_heads must be positive and divide hidden_dim "
                f"(got heads={self.state_token_num_heads}, hidden_dim={self.hidden_dim})"
            )
        self.state_token_norm = nn.LayerNorm(self.state_token_feature_dim)
        self.state_token_proj = nn.Linear(self.state_token_feature_dim, self.hidden_dim)
        self.state_queries = nn.Parameter(torch.empty(1, self.num_queries, self.hidden_dim))
        self.state_cross_attn = nn.MultiheadAttention(
            self.hidden_dim,
            self.state_token_num_heads,
            batch_first=True,
        )
        self.state_token_ff = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out = nn.Linear(self.hidden_dim, 3 * self.model_channels)
        self.gate = nn.Parameter(torch.full((1,), self.gate_init, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.state_token_norm.reset_parameters()
        self.state_token_proj.reset_parameters()
        nn.init.normal_(self.state_queries, mean=0.0, std=0.02)
        self.state_cross_attn._reset_parameters()
        self.state_token_ff[0].reset_parameters()
        self.state_token_ff[1].reset_parameters()
        self.state_token_ff[3].reset_parameters()
        self.out_norm.reset_parameters()
        self.out.reset_parameters()
        if self.zero_init_output:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.gate.fill_(self.gate_init)

    def forward(
        self,
        adapter_state_tokens: torch.Tensor,
        adapter_state_token_mask: torch.Tensor | None,
        *,
        timesteps_B_T: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if adapter_state_tokens.ndim == 2:
            adapter_state_tokens = adapter_state_tokens.unsqueeze(0)
        if adapter_state_tokens.ndim != 3:
            raise ValueError(
                "Expected adapter_state_tokens shape [B,N,F], "
                f"got {tuple(adapter_state_tokens.shape)}"
            )
        if adapter_state_tokens.shape[-1] != self.state_token_feature_dim:
            raise ValueError(
                f"Expected adapter_state_tokens feature dim {self.state_token_feature_dim}, "
                f"got {adapter_state_tokens.shape[-1]}"
            )
        raw_tokens = adapter_state_tokens.to(device=device, dtype=torch.float32)
        if adapter_state_token_mask is None:
            valid = torch.linalg.vector_norm(raw_tokens, dim=-1) > self.zero_preserve_eps
        else:
            valid = adapter_state_token_mask.to(device=device)
            if valid.ndim == 1:
                valid = valid.unsqueeze(0)
            valid = valid.to(dtype=torch.bool)
        if valid.shape[0] != raw_tokens.shape[0]:
            if valid.shape[0] != 1:
                raise ValueError(
                    f"adapter_state_token_mask batch {valid.shape[0]} does not match tokens batch {raw_tokens.shape[0]}"
                )
            valid = valid.expand(raw_tokens.shape[0], -1)
        token_features = raw_tokens.to(dtype=self.state_token_norm.weight.dtype)
        projected = self.state_token_proj(self.state_token_norm(token_features))
        projected = projected * valid.to(dtype=projected.dtype).unsqueeze(-1)
        queries = self.state_queries.to(device=device, dtype=projected.dtype).expand(projected.shape[0], -1, -1)
        attended, _ = self.state_cross_attn(queries, projected, projected, need_weights=False)
        attended = attended + self.state_token_ff(attended)
        pooled = self.out_norm(attended.mean(dim=1))
        delta = self.out(pooled)
        present = valid.any(dim=1, keepdim=True).to(dtype=delta.dtype)
        if self.zero_preserve:
            delta = delta * present
        delta = self.gate.to(dtype=delta.dtype) * delta
        if timesteps_B_T.ndim == 1:
            timesteps_B_T = timesteps_B_T.unsqueeze(1)
        delta = delta.unsqueeze(1).expand(-1, timesteps_B_T.shape[1], -1)
        return delta.to(device=device, dtype=dtype)


class StateBeliefCrossAttentionAdapter(nn.Module):
    """Project typed belief/state tokens to DiT-native cross-attention context.

    Unlike the text-prefix adapter, this never writes into T5 embeddings.  Unlike
    the AdaLN adapter, it preserves the per-slot token sequence so each DiT
    block can directly attend to progress, target-delta, binding, geometry, and
    uncertainty tokens.
    """

    def __init__(
        self,
        *,
        out_dim: int,
        hidden_dim: int = 512,
        max_state_tokens: int = 32,
        state_token_feature_dim: int = 64,
        state_token_num_heads: int = 8,
        retrieval_num_queries: int = 0,
        retrieval_gate_init: float = 0.0,
        include_raw_tokens: bool = True,
        zero_preserve: bool = True,
        zero_preserve_eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_state_tokens = int(max_state_tokens)
        self.state_token_feature_dim = int(state_token_feature_dim)
        self.state_token_num_heads = int(state_token_num_heads)
        self.retrieval_num_queries = int(retrieval_num_queries)
        self.retrieval_gate_init = float(retrieval_gate_init)
        self.include_raw_tokens = bool(include_raw_tokens)
        self.zero_preserve = bool(zero_preserve)
        self.zero_preserve_eps = float(zero_preserve_eps)
        if self.state_token_num_heads <= 0 or self.out_dim % self.state_token_num_heads != 0:
            raise ValueError(
                "state_token_num_heads must be positive and divide out_dim "
                f"(got heads={self.state_token_num_heads}, out_dim={self.out_dim})"
            )
        self.token_norm = nn.LayerNorm(self.state_token_feature_dim)
        self.project = nn.Sequential(
            nn.Linear(self.state_token_feature_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.out_dim),
        )
        self.output_norm = nn.LayerNorm(self.out_dim)
        if self.retrieval_num_queries > 0:
            self.memory_queries = nn.Parameter(torch.empty(1, self.retrieval_num_queries, self.out_dim))
            self.memory_cross_attn = nn.MultiheadAttention(
                self.out_dim,
                self.state_token_num_heads,
                batch_first=True,
            )
            self.memory_gate = nn.Linear(2 * self.out_dim, self.out_dim)
            self.memory_ff = nn.Sequential(
                nn.LayerNorm(self.out_dim),
                nn.Linear(self.out_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.out_dim),
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.token_norm.reset_parameters()
        self.project[0].reset_parameters()
        self.project[2].reset_parameters()
        self.output_norm.reset_parameters()
        if self.retrieval_num_queries > 0:
            nn.init.normal_(self.memory_queries, mean=0.0, std=0.02)
            self.memory_cross_attn._reset_parameters()
            self.memory_gate.reset_parameters()
            with torch.no_grad():
                self.memory_gate.bias.fill_(self.retrieval_gate_init)
            self.memory_ff[0].reset_parameters()
            self.memory_ff[1].reset_parameters()
            self.memory_ff[3].reset_parameters()

    def forward(
        self,
        adapter_state_tokens: torch.Tensor,
        adapter_state_token_mask: torch.Tensor | None,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if adapter_state_tokens.ndim == 2:
            adapter_state_tokens = adapter_state_tokens.unsqueeze(0)
        if adapter_state_tokens.ndim != 3:
            raise ValueError(
                "Expected adapter_state_tokens shape [B,N,F], "
                f"got {tuple(adapter_state_tokens.shape)}"
            )
        if adapter_state_tokens.shape[-1] != self.state_token_feature_dim:
            raise ValueError(
                f"Expected adapter_state_tokens feature dim {self.state_token_feature_dim}, "
                f"got {adapter_state_tokens.shape[-1]}"
            )
        raw_tokens = adapter_state_tokens.to(device=device, dtype=torch.float32)
        if adapter_state_token_mask is None:
            valid = torch.linalg.vector_norm(raw_tokens, dim=-1) > self.zero_preserve_eps
        else:
            valid = adapter_state_token_mask.to(device=device)
            if valid.ndim == 1:
                valid = valid.unsqueeze(0)
            valid = valid.to(dtype=torch.bool)
        if valid.shape[0] != raw_tokens.shape[0]:
            if valid.shape[0] != 1:
                raise ValueError(
                    f"adapter_state_token_mask batch {valid.shape[0]} does not match tokens batch {raw_tokens.shape[0]}"
                )
            valid = valid.expand(raw_tokens.shape[0], -1)
        projected = self.project(self.token_norm(raw_tokens.to(dtype=self.token_norm.weight.dtype)))
        projected = self.output_norm(projected)
        if self.zero_preserve:
            projected = projected * valid.to(dtype=projected.dtype).unsqueeze(-1)
        if self.retrieval_num_queries <= 0:
            return projected.to(device=device, dtype=dtype)

        queries = self.memory_queries.to(device=device, dtype=projected.dtype).expand(projected.shape[0], -1, -1)
        key_padding_mask = ~valid
        if bool(key_padding_mask.all(dim=1).any()):
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[key_padding_mask.all(dim=1)] = False
        retrieved, _ = self.memory_cross_attn(
            queries,
            projected,
            projected,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        gate = torch.sigmoid(self.memory_gate(torch.cat([queries, retrieved], dim=-1)))
        fused = gate * queries + (1.0 - gate) * retrieved
        fused = fused + self.memory_ff(fused)
        if self.zero_preserve:
            present = valid.any(dim=1, keepdim=True).to(dtype=fused.dtype).unsqueeze(-1)
            fused = fused * present
        context = torch.cat([projected, fused], dim=1) if self.include_raw_tokens else fused
        return context.to(device=device, dtype=dtype)


@attrs.define(slots=False)
class CosmosPolicyModelConfig(BaseText2WorldModelConfig):
    """
    Extended config for Cosmos Policy diffusion model.
    Uses Cosmos Policy's HybridEDMSDE instead of the original EDMSDE.
    Also adds policy-specific parameters for loss masking and action prediction.
    """

    sde: LazyDict = L(HybridEDMSDE)(
        # Note: Most of these values get overridden later in the experiment configs
        p_mean=0.0,
        p_std=1.0,
        sigma_max=80,
        sigma_min=0.0002,
        hybrid_sigma_distribution=True,
        uniform_lower=1.0,
        uniform_upper=85.0,
    )

    # Whether to use loss masking to separate action, future state, and value prediction
    # - Policy prediction: only take loss on action predictions
    # - World model prediction: only take loss on future state predictions
    # - Value function prediction: only take loss on value predictions
    mask_loss_for_action_future_state_prediction: bool = False
    # Whether to use loss masking on value prediction during policy predictions (so we only take loss on action + future state predictions)
    mask_value_prediction_loss_for_policy_prediction: bool = False
    # Whether to mask out some inputs (current state and action) during future state value prediction
    mask_current_state_action_for_value_prediction: bool = False
    # Whether to mask out some inputs (future state) during Q(s,a) prediction
    mask_future_state_for_qvalue_prediction: bool = False

    # Action loss multiplier (if greater than 1, upweights loss on predicting actions relative to other losses)
    # (Must be an integer - or will be cast to an integer later!)
    action_loss_multiplier: int = 1
    # Optional GRPO actor objective for value-guided VLA/VAM post-training.
    # Cosmos actions are diffusion latents rather than autoregressive tokens, so
    # the action-frame denoising loss is used as a negative log-probability
    # proxy before applying the usual old/new ratio clipping.
    grpo_actor_loss_weight: float = 0.0
    grpo_bc_anchor_weight: float = 0.0
    grpo_loss_temperature: float = 0.05
    grpo_clip_ratio_low: float = 0.2
    grpo_clip_ratio_high: float = 0.28
    grpo_clip_ratio_c: float = 3.0
    # Optional memory counterfactual objective. When enabled and the batch
    # contains memory_frame_negative, the model is trained to make the
    # correct-memory action loss lower than the negative-memory action loss.
    memory_counterfactual_loss_weight: float = 0.0
    memory_counterfactual_margin: float = 0.0
    adapter_state_conditioning_enabled: bool = False
    adapter_state_injection_mode: str = "text_prefix"
    adapter_state_dim: int = 36
    adapter_state_num_prefix_tokens: int = 8
    adapter_state_token_dim: int = 1024
    adapter_state_wam_hidden_dim: int = 2048
    adapter_state_hidden_dim: int = 512
    adapter_state_gate_init: float = 0.0
    adapter_state_zero_init_output: bool = False
    adapter_state_belief_crossattn_enabled: bool = False
    adapter_state_belief_crossattn_dim: int = 2048
    adapter_state_belief_crossattn_gate_init: float = 1.0
    adapter_state_belief_crossattn_zero_init_output: bool = True
    adapter_state_belief_crossattn_retrieval_num_queries: int = 0
    adapter_state_belief_crossattn_retrieval_gate_init: float = 0.0
    adapter_state_belief_crossattn_include_raw_tokens: bool = True
    adapter_state_use_typed_tokens: bool = False
    adapter_state_max_tokens: int = 32
    adapter_state_token_feature_dim: int = 64
    adapter_state_token_num_heads: int = 8
    adapter_state_zero_preserve: bool = False
    adapter_state_zero_preserve_eps: float = 1e-8
    adapter_state_token_placement: str = "leading"
    adapter_state_freeze_dit: bool = False
    adapter_state_dit_trainable_patterns: str = ""
    adapter_state_counterfactual_loss_weight: float = 0.0
    adapter_state_counterfactual_margin: float = 0.0
    adapter_state_behavior_negative_loss_weight: float = 0.0
    # Stage-A positive-control objective for belief/state tokens. This compares
    # correct-B action denoising loss against an internally constructed zero-B
    # baseline on the same observation, action target, noise, and sigma.
    adapter_state_positive_zero_loss_weight: float = 0.0
    adapter_state_positive_zero_margin: float = 0.0
    # Optional auxiliary state-proposal objective. This predicts whether the
    # current chunk completes the active postcondition; it is for planning and
    # does not update authoritative persistent state.
    memory_slot_success_loss_weight: float = 0.0
    memory_slot_success_pos_weight: float = 1.0
    memory_slot_success_head_hidden_dim: int = 128
    memory_slot_success_feature_dim: int = 0

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        assert not (
            self.mask_loss_for_action_future_state_prediction and self.mask_value_prediction_loss_for_policy_prediction
        ), (
            "Cannot enable both mask_loss_for_action_future_state_prediction and mask_value_prediction_loss_for_policy_prediction!"
        )


class CosmosPolicyDiffusionModel(BaseDiffusionModel):
    """
    Cosmos Policy Diffusion Model - extends Text2WorldModel with policy-specific functionality.

    Adds support for:
    - Action chunk prediction and injection
    - Proprioception (proprio) prediction and injection
    - Value function prediction
    - Loss masking for different prediction types (action, future state, value)
    - Multi-component loss tracking
    """

    def __init__(self, config: CosmosPolicyModelConfig):
        super().__init__(config)
        self.config: CosmosPolicyModelConfig = config

        # Cosmos Policy SDE and Sampler
        self.sde = lazy_instantiate(config.sde)
        self.sampler = CosmosPolicySampler()
        self.adapter_state_prefix = self._build_adapter_state_prefix(config)
        self.adapter_state_adaln = self._build_adapter_state_adaln(config)
        self.adapter_state_belief_crossattn = self._build_adapter_state_belief_crossattn(config)
        self.memory_slot_success_head = self._build_memory_slot_success_head(config)

    @staticmethod
    def _memory_slot_success_feature_dim(config: CosmosPolicyModelConfig) -> int:
        feature_dim = int(config.memory_slot_success_feature_dim)
        if feature_dim <= 0:
            state_feature_dim = (
                int(config.adapter_state_max_tokens) * int(config.adapter_state_token_feature_dim)
                if bool(getattr(config, "adapter_state_use_typed_tokens", False))
                else int(config.adapter_state_dim)
            )
            feature_dim = 5 * 2 * int(config.state_ch) + state_feature_dim
        return feature_dim

    @classmethod
    def _build_memory_slot_success_head(cls, config: CosmosPolicyModelConfig) -> nn.Module | None:
        if float(config.memory_slot_success_loss_weight) <= 0:
            return None
        hidden_dim = int(config.memory_slot_success_head_hidden_dim)
        feature_dim = cls._memory_slot_success_feature_dim(config)
        if hidden_dim > 0:
            return nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
        return nn.Linear(feature_dim, 1)

    @staticmethod
    def _build_adapter_state_prefix(config: CosmosPolicyModelConfig) -> nn.Module | None:
        if not bool(getattr(config, "adapter_state_conditioning_enabled", False)):
            return None
        if str(getattr(config, "adapter_state_injection_mode", "text_prefix")) != "text_prefix":
            return None
        adapter = StateTextPrefixAdapter(
            state_dim=int(config.adapter_state_dim),
            num_prefix_tokens=int(config.adapter_state_num_prefix_tokens),
            token_dim=int(config.adapter_state_token_dim),
            hidden_dim=int(config.adapter_state_hidden_dim),
            gate_init=float(config.adapter_state_gate_init),
            zero_init_output=bool(config.adapter_state_zero_init_output),
            zero_preserve=bool(config.adapter_state_zero_preserve),
            zero_preserve_eps=float(config.adapter_state_zero_preserve_eps),
            token_placement=str(config.adapter_state_token_placement),
            use_typed_tokens=bool(getattr(config, "adapter_state_use_typed_tokens", False)),
            max_state_tokens=int(getattr(config, "adapter_state_max_tokens", 32)),
            state_token_feature_dim=int(getattr(config, "adapter_state_token_feature_dim", 64)),
            state_token_num_heads=int(getattr(config, "adapter_state_token_num_heads", 8)),
        )
        adapter.reset_parameters()
        return adapter

    @staticmethod
    def _build_adapter_state_adaln(config: CosmosPolicyModelConfig) -> nn.Module | None:
        if not bool(getattr(config, "adapter_state_conditioning_enabled", False)):
            return None
        mode = str(getattr(config, "adapter_state_injection_mode", "text_prefix"))
        if mode not in {"adaln_lora", "adaln_lora_crossattn", "pcmb_adaln_crossattn"}:
            return None
        return StateAdaLNModulationAdapter(
            model_channels=int(getattr(config, "adapter_state_wam_hidden_dim", 2048)),
            hidden_dim=int(config.adapter_state_hidden_dim),
            num_queries=int(config.adapter_state_num_prefix_tokens),
            max_state_tokens=int(getattr(config, "adapter_state_max_tokens", 32)),
            state_token_feature_dim=int(getattr(config, "adapter_state_token_feature_dim", 64)),
            state_token_num_heads=int(getattr(config, "adapter_state_token_num_heads", 8)),
            gate_init=float(config.adapter_state_gate_init),
            zero_init_output=bool(config.adapter_state_zero_init_output),
            zero_preserve=bool(config.adapter_state_zero_preserve),
            zero_preserve_eps=float(config.adapter_state_zero_preserve_eps),
        )

    @staticmethod
    def _build_adapter_state_belief_crossattn(config: CosmosPolicyModelConfig) -> nn.Module | None:
        if not bool(getattr(config, "adapter_state_conditioning_enabled", False)):
            return None
        mode = str(getattr(config, "adapter_state_injection_mode", "text_prefix"))
        if mode not in {"belief_crossattn", "adaln_lora_crossattn", "pcmb_crossattn", "pcmb_adaln_crossattn"}:
            return None
        if not bool(getattr(config, "adapter_state_belief_crossattn_enabled", False)):
            return None
        retrieval_num_queries = (
            int(getattr(config, "adapter_state_belief_crossattn_retrieval_num_queries", 0))
            if mode in {"pcmb_crossattn", "pcmb_adaln_crossattn"}
            else 0
        )
        return StateBeliefCrossAttentionAdapter(
            out_dim=int(getattr(config, "adapter_state_belief_crossattn_dim", 2048)),
            hidden_dim=int(config.adapter_state_hidden_dim),
            max_state_tokens=int(getattr(config, "adapter_state_max_tokens", 32)),
            state_token_feature_dim=int(getattr(config, "adapter_state_token_feature_dim", 64)),
            state_token_num_heads=int(getattr(config, "adapter_state_token_num_heads", 8)),
            retrieval_num_queries=retrieval_num_queries,
            retrieval_gate_init=float(
                getattr(config, "adapter_state_belief_crossattn_retrieval_gate_init", 0.0)
            ),
            include_raw_tokens=bool(
                getattr(config, "adapter_state_belief_crossattn_include_raw_tokens", True)
            ),
            zero_preserve=bool(config.adapter_state_zero_preserve),
            zero_preserve_eps=float(config.adapter_state_zero_preserve_eps),
        )

    def build_net(self):
        """Build the DiT net while keeping state heads outside the FSDP root."""
        config = self.config
        init_device = "meta"
        with misc.timer("Creating PyTorch model"):
            with torch.device(init_device):
                net = lazy_instantiate(config.net)
                if config.use_lora:
                    self.add_lora(
                        net,
                        lora_rank=config.lora_rank,
                        lora_alpha=config.lora_alpha,
                        lora_target_modules=config.lora_target_modules,
                        init_lora_weights=config.init_lora_weights,
                    )

            self._param_count = count_params(net, verbose=False)

            if self.fsdp_device_mesh:
                net.fully_shard(mesh=self.fsdp_device_mesh)
                net = fully_shard(net, mesh=self.fsdp_device_mesh, reshard_after_forward=True)

            with misc.timer("meta to cuda and broadcast model states"):
                net.to_empty(device="cuda")
                net.init_weights()

            if self.fsdp_device_mesh:
                broadcast_dtensor_model_states(net, self.fsdp_device_mesh)
                for name, param in net.named_parameters():
                    assert isinstance(param, DTensor), f"param should be DTensor, {name} got {type(param)}"
        if int(os.environ.get("COSMOS_PREDICT2_OFFLOAD_DIT", "0")) > 0:
            net.cpu()
        if bool(getattr(config, "adapter_state_freeze_dit", False)):
            for param in net.parameters():
                param.requires_grad = False
            patterns = [
                pattern.strip()
                for pattern in str(getattr(config, "adapter_state_dit_trainable_patterns", "") or "").split(",")
                if pattern.strip()
            ]
            matched_params = 0
            matched_tensors = 0
            if patterns:
                for name, param in net.named_parameters():
                    if any(pattern in name for pattern in patterns):
                        param.requires_grad = True
                        matched_params += int(param.numel())
                        matched_tensors += 1
            log.critical(
                "adapter_state_freeze_dit=True: frozen Cosmos DiT parameters; "
                f"trainable_patterns={patterns} matched_tensors={matched_tensors} "
                f"matched_params={matched_params}. Adapter/state heads remain trainable."
            )
        return net

    def init_optimizer_scheduler(
        self, optimizer_config: LazyDict, scheduler_config: LazyDict
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        trainable = nn.Module()
        trainable.net = self.net
        if self.adapter_state_prefix is not None:
            trainable.adapter_state_prefix = self.adapter_state_prefix
        if self.adapter_state_adaln is not None:
            trainable.adapter_state_adaln = self.adapter_state_adaln
        if self.adapter_state_belief_crossattn is not None:
            trainable.adapter_state_belief_crossattn = self.adapter_state_belief_crossattn
        if self.memory_slot_success_head is not None:
            trainable.memory_slot_success_head = self.memory_slot_success_head
        optimizer = lazy_instantiate(optimizer_config, model=trainable)
        scheduler = get_base_scheduler(optimizer, self, scheduler_config)
        return optimizer, scheduler

    def on_after_backward(self, iteration: int = 0) -> None:
        del iteration
        if self.config.fsdp_shard_size <= 1 or not dist.is_available() or not dist.is_initialized():
            return
        world_size = dist.get_world_size()
        if world_size <= 1:
            return
        for module in (
            self.adapter_state_prefix,
            self.adapter_state_adaln,
            self.adapter_state_belief_crossattn,
            self.memory_slot_success_head,
        ):
            if module is None:
                continue
            for param in module.parameters():
                if param.requires_grad and param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                    param.grad.div_(world_size)

    def state_dict(self) -> Dict[str, Any]:
        state_dict = super().state_dict()
        if self.adapter_state_prefix is not None:
            state_dict.update(self.adapter_state_prefix.state_dict(prefix="adapter_state_prefix."))
        if self.adapter_state_adaln is not None:
            state_dict.update(self.adapter_state_adaln.state_dict(prefix="adapter_state_adaln."))
        if self.adapter_state_belief_crossattn is not None:
            state_dict.update(
                self.adapter_state_belief_crossattn.state_dict(prefix="adapter_state_belief_crossattn.")
            )
        if self.memory_slot_success_head is not None:
            state_dict.update(self.memory_slot_success_head.state_dict(prefix="memory_slot_success_head."))
        return state_dict

    @staticmethod
    def _pop_prefixed_state_dict(
        state_dict: Mapping[str, Any],
        prefix: str,
        legacy_prefix: str | None = None,
    ) -> tuple[OrderedDict[str, Any], OrderedDict[str, Any]]:
        remaining = OrderedDict()
        module_state = OrderedDict()
        for key, value in state_dict.items():
            if key.startswith(prefix):
                module_state[key[len(prefix) :]] = value
            elif legacy_prefix is not None and key.startswith(legacy_prefix):
                module_state[key[len(legacy_prefix) :]] = value
            else:
                remaining[key] = value
        return remaining, module_state

    @staticmethod
    def _load_optional_module_state(
        module: nn.Module | None,
        module_state: Mapping[str, Any],
        prefix: str,
        strict: bool,
        assign: bool,
    ) -> _IncompatibleKeys:
        if module is None:
            unexpected = [f"{prefix}{key}" for key in module_state]
            return _IncompatibleKeys(missing_keys=[], unexpected_keys=unexpected)
        if not module_state:
            missing = [f"{prefix}{key}" for key in module.state_dict().keys()] if strict else []
            return _IncompatibleKeys(missing_keys=missing, unexpected_keys=[])
        result = module.load_state_dict(module_state, strict=strict, assign=assign)
        return _IncompatibleKeys(
            missing_keys=[f"{prefix}{key}" for key in result.missing_keys],
            unexpected_keys=[f"{prefix}{key}" for key in result.unexpected_keys],
        )

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):
        base_state_dict, adapter_state = self._pop_prefixed_state_dict(
            state_dict,
            prefix="adapter_state_prefix.",
            legacy_prefix="net.adapter_state_prefix.",
        )
        base_state_dict, adapter_adaln_state = self._pop_prefixed_state_dict(
            base_state_dict,
            prefix="adapter_state_adaln.",
            legacy_prefix="net.adapter_state_adaln.",
        )
        base_state_dict, adapter_belief_crossattn_state = self._pop_prefixed_state_dict(
            base_state_dict,
            prefix="adapter_state_belief_crossattn.",
            legacy_prefix="net.adapter_state_belief_crossattn.",
        )
        base_state_dict, slot_head_state = self._pop_prefixed_state_dict(
            base_state_dict,
            prefix="memory_slot_success_head.",
            legacy_prefix="net.memory_slot_success_head.",
        )

        base_result = super().load_state_dict(base_state_dict, strict=strict, assign=assign)
        missing_keys = []
        unexpected_keys = []
        if base_result is not None:
            missing_keys.extend(base_result.missing_keys)
            unexpected_keys.extend(base_result.unexpected_keys)

        adapter_result = self._load_optional_module_state(
            self.adapter_state_prefix,
            adapter_state,
            prefix="adapter_state_prefix.",
            strict=strict,
            assign=assign,
        )
        adapter_adaln_result = self._load_optional_module_state(
            self.adapter_state_adaln,
            adapter_adaln_state,
            prefix="adapter_state_adaln.",
            strict=strict,
            assign=assign,
        )
        adapter_belief_crossattn_result = self._load_optional_module_state(
            self.adapter_state_belief_crossattn,
            adapter_belief_crossattn_state,
            prefix="adapter_state_belief_crossattn.",
            strict=strict,
            assign=assign,
        )
        slot_head_result = self._load_optional_module_state(
            self.memory_slot_success_head,
            slot_head_state,
            prefix="memory_slot_success_head.",
            strict=strict,
            assign=assign,
        )
        missing_keys.extend(adapter_result.missing_keys)
        missing_keys.extend(adapter_adaln_result.missing_keys)
        missing_keys.extend(adapter_belief_crossattn_result.missing_keys)
        missing_keys.extend(slot_head_result.missing_keys)
        unexpected_keys.extend(adapter_result.unexpected_keys)
        unexpected_keys.extend(adapter_adaln_result.unexpected_keys)
        unexpected_keys.extend(adapter_belief_crossattn_result.unexpected_keys)
        unexpected_keys.extend(slot_head_result.unexpected_keys)
        return _IncompatibleKeys(missing_keys=missing_keys, unexpected_keys=unexpected_keys)

    def _apply_adapter_state_to_condition(
        self,
        condition: Text2WorldCondition,
        data_batch: dict[str, torch.Tensor],
        adapter_state_key: str = "adapter_state",
    ) -> Text2WorldCondition:
        if not bool(getattr(self.config, "adapter_state_conditioning_enabled", False)):
            return condition
        adapter_state = data_batch.get(adapter_state_key)
        if adapter_state_key == "adapter_state_negative":
            adapter_state_tokens = data_batch.get("adapter_state_tokens_negative")
            adapter_state_token_mask = data_batch.get("adapter_state_token_mask_negative")
        else:
            adapter_state_tokens = data_batch.get("adapter_state_tokens")
            adapter_state_token_mask = data_batch.get("adapter_state_token_mask")
        mode = str(getattr(self.config, "adapter_state_injection_mode", "text_prefix"))
        if mode in {
            "adaln_lora",
            "belief_crossattn",
            "adaln_lora_crossattn",
            "pcmb_crossattn",
            "pcmb_adaln_crossattn",
        }:
            if adapter_state_tokens is None:
                return condition
            if self.adapter_state_adaln is not None:
                condition.belief_adaln_tokens = adapter_state_tokens
                condition.belief_adaln_token_mask = adapter_state_token_mask
                condition.belief_adaln_lora = None
            if self.adapter_state_belief_crossattn is not None:
                condition.belief_crossattn_tokens = adapter_state_tokens
                condition.belief_crossattn_token_mask = adapter_state_token_mask
                condition.belief_crossattn_emb = None
            return condition
        adapter = self.adapter_state_prefix
        if adapter is None or condition.crossattn_emb is None:
            return condition
        if adapter_state is None and adapter_state_tokens is None:
            return condition
        condition.crossattn_emb = adapter(
            condition.crossattn_emb,
            adapter_state,
            adapter_state_tokens=adapter_state_tokens,
            adapter_state_token_mask=adapter_state_token_mask,
        )
        return condition

    @staticmethod
    def _net_condition_kwargs_without_belief_sources(condition: Text2WorldCondition) -> dict[str, Any]:
        kwargs = condition.to_dict()
        kwargs.pop("belief_adaln_tokens", None)
        kwargs.pop("belief_adaln_token_mask", None)
        kwargs.pop("belief_crossattn_tokens", None)
        kwargs.pop("belief_crossattn_token_mask", None)
        return kwargs

    def _belief_adaln_lora_from_condition(
        self,
        condition: Text2WorldCondition,
        timesteps_B_T: torch.Tensor,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self.adapter_state_adaln is None:
            return getattr(condition, "belief_adaln_lora", None)
        tokens = getattr(condition, "belief_adaln_tokens", None)
        if tokens is None:
            return getattr(condition, "belief_adaln_lora", None)
        return self.adapter_state_adaln(
            tokens,
            getattr(condition, "belief_adaln_token_mask", None),
            timesteps_B_T=timesteps_B_T,
            dtype=dtype,
            device=device,
        )

    def _belief_crossattn_emb_from_condition(
        self,
        condition: Text2WorldCondition,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        if self.adapter_state_belief_crossattn is None:
            return getattr(condition, "belief_crossattn_emb", None)
        tokens = getattr(condition, "belief_crossattn_tokens", None)
        if tokens is None:
            return getattr(condition, "belief_crossattn_emb", None)
        return self.adapter_state_belief_crossattn(
            tokens,
            getattr(condition, "belief_crossattn_token_mask", None),
            dtype=dtype,
            device=device,
        )

    @staticmethod
    def _shallow_copy_condition(condition: Text2WorldCondition) -> Text2WorldCondition:
        return type(condition)(**condition.to_dict(skip_underscore=False))

    @staticmethod
    def _make_zero_adapter_state_batch(data_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        zero_state_batch = dict(data_batch)
        if data_batch.get("adapter_state") is not None:
            zero_state_batch["adapter_state"] = torch.zeros_like(data_batch["adapter_state"])
        if data_batch.get("adapter_state_tokens") is not None:
            zero_state_batch["adapter_state_tokens"] = torch.zeros_like(data_batch["adapter_state_tokens"])
        if data_batch.get("adapter_state_token_mask") is not None:
            zero_state_batch["adapter_state_token_mask"] = torch.zeros_like(data_batch["adapter_state_token_mask"])
        return zero_state_batch

    def _condition_with_adapter_state_batch(
        self,
        data_batch: dict[str, torch.Tensor],
        reference_condition: Text2WorldCondition,
    ) -> Text2WorldCondition:
        text_condition = self.conditioner(data_batch).edit_data_type(reference_condition.data_type)
        text_condition = self._apply_adapter_state_to_condition(text_condition, data_batch)
        _, text_condition, _, _ = self.broadcast_split_for_model_parallelsim(
            None,
            text_condition,
            None,
            None,
        )
        condition = self._shallow_copy_condition(reference_condition)
        condition.crossattn_emb = text_condition.crossattn_emb
        condition.padding_mask = text_condition.padding_mask
        condition.fps = text_condition.fps
        condition.belief_adaln_tokens = text_condition.belief_adaln_tokens
        condition.belief_adaln_token_mask = text_condition.belief_adaln_token_mask
        condition.belief_adaln_lora = text_condition.belief_adaln_lora
        condition.belief_crossattn_tokens = text_condition.belief_crossattn_tokens
        condition.belief_crossattn_token_mask = text_condition.belief_crossattn_token_mask
        condition.belief_crossattn_emb = text_condition.belief_crossattn_emb
        return condition

    def get_data_and_condition(
        self, data_batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, Text2WorldCondition]:
        raw_state, latent_state, condition = super().get_data_and_condition(data_batch)
        condition = self._apply_adapter_state_to_condition(condition, data_batch)
        return raw_state, latent_state, condition

    def denoise(
        self,
        xt_B_C_T_H_W: torch.Tensor,
        sigma: torch.Tensor,
        condition: Text2WorldCondition,
    ) -> DenoisePrediction:
        if sigma.ndim == 1:
            sigma_B_T = rearrange(sigma, "b -> b 1")
        elif sigma.ndim == 2:
            sigma_B_T = sigma
        else:
            raise ValueError(f"sigma shape {sigma.shape} is not supported")
        sigma_B_1_T_1_1 = rearrange(sigma_B_T, "b t -> b 1 t 1 1")
        c_skip_B_1_T_1_1, c_out_B_1_T_1_1, c_in_B_1_T_1_1, c_noise_B_1_T_1_1 = self.scaling(
            sigma=sigma_B_1_T_1_1
        )
        timesteps_B_T = c_noise_B_1_T_1_1.squeeze(dim=[1, 3, 4]).to(**self.tensor_kwargs)
        condition_kwargs = self._net_condition_kwargs_without_belief_sources(condition)
        belief_adaln_lora = self._belief_adaln_lora_from_condition(
            condition,
            timesteps_B_T,
            dtype=self.tensor_kwargs["dtype"],
            device=xt_B_C_T_H_W.device,
        )
        condition_kwargs["belief_adaln_lora"] = belief_adaln_lora
        belief_crossattn_emb = self._belief_crossattn_emb_from_condition(
            condition,
            dtype=self.tensor_kwargs["dtype"],
            device=xt_B_C_T_H_W.device,
        )
        condition_kwargs["belief_crossattn_emb"] = belief_crossattn_emb
        net_output_B_C_T_H_W = self.net(
            x_B_C_T_H_W=(xt_B_C_T_H_W * c_in_B_1_T_1_1).to(**self.tensor_kwargs),
            timesteps_B_T=timesteps_B_T,
            **condition_kwargs,
        ).float()
        x0_pred_B_C_T_H_W = c_skip_B_1_T_1_1 * xt_B_C_T_H_W + c_out_B_1_T_1_1 * net_output_B_C_T_H_W
        eps_pred_B_C_T_H_W = (xt_B_C_T_H_W - x0_pred_B_C_T_H_W) / sigma_B_1_T_1_1
        return DenoisePrediction(x0_pred_B_C_T_H_W, eps_pred_B_C_T_H_W, None)

    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """
        Performs a single training step for the Cosmos Policy diffusion model.

        Extended from base to pass policy-specific data (actions, proprio, values, masks).

        Args:
            data_batch (dict): raw data batch draw from the training data loader.
            iteration (int): Current iteration number.

        Returns:
            tuple: A tuple containing two elements:
                - dict: additional data that used to debug / logging / callbacks
                - Tensor: The computed loss for the training step as a PyTorch Tensor.
        """
        self._update_train_stats(data_batch)

        # Obtain text embeddings online
        if self.config.text_encoder_config is not None and self.config.text_encoder_config.compute_online:
            text_embeddings = self.text_encoder.compute_text_embeddings_online(data_batch, self.input_caption_key)
            data_batch["t5_text_embeddings"] = text_embeddings
            data_batch["t5_text_mask"] = torch.ones(text_embeddings.shape[0], text_embeddings.shape[1], device="cuda")

        # Get the input data to noise and denoise~(image, video) and the corresponding conditioner.
        _, x0_B_C_T_H_W, condition = self.get_data_and_condition(data_batch)

        # Sample pertubation noise levels and N(0, 1) noises
        sigma_B_T, epsilon_B_C_T_H_W = self.draw_training_sigma_and_epsilon(x0_B_C_T_H_W.size(), condition)

        # Broadcast and split the input data and condition for model parallelism
        x0_B_C_T_H_W, condition, epsilon_B_C_T_H_W, sigma_B_T = self.broadcast_split_for_model_parallelsim(
            x0_B_C_T_H_W, condition, epsilon_B_C_T_H_W, sigma_B_T
        )
        output_batch, kendall_loss, _, _ = self.compute_loss_with_epsilon_and_sigma(
            x0_B_C_T_H_W.clone(),
            condition,
            epsilon_B_C_T_H_W,
            sigma_B_T,
            action_chunk=data_batch["actions"],
            action_indices=data_batch["action_latent_idx"],
            proprio=data_batch["proprio"],
            current_proprio_indices=data_batch["current_proprio_latent_idx"],
            future_proprio=data_batch["future_proprio"],
            future_proprio_indices=data_batch["future_proprio_latent_idx"],
            future_wrist_image_indices=data_batch["future_wrist_image_latent_idx"],
            future_wrist_image2_indices=(
                data_batch["future_wrist_image2_latent_idx"] if "future_wrist_image2_latent_idx" in data_batch else None
            ),
            future_image_indices=data_batch["future_image_latent_idx"],
            future_image2_indices=(
                data_batch["future_image2_latent_idx"] if "future_image2_latent_idx" in data_batch else None
            ),
            rollout_data_mask=data_batch["rollout_data_mask"],
            world_model_sample_mask=data_batch["world_model_sample_mask"],
            value_function_sample_mask=data_batch["value_function_sample_mask"],
            value_function_return=data_batch["value_function_return"],
            value_indices=data_batch["value_latent_idx"],
            memory_frame=data_batch.get("memory_frame"),
            memory_frame_indices=data_batch.get("memory_frame_latent_idx"),
        )

        grpo_enabled = (
            float(getattr(self.config, "grpo_actor_loss_weight", 0.0)) > 0
            and data_batch.get("grpo_advantage") is not None
            and data_batch.get("grpo_valid") is not None
        )
        sample_weight = data_batch.get("sample_weight")
        normalized_sample_weight = None
        if sample_weight is not None and not grpo_enabled:
            normalized_sample_weight = sample_weight.to(
                device=kendall_loss.device,
                dtype=kendall_loss.dtype,
            ).reshape(-1)
            if normalized_sample_weight.numel() == kendall_loss.shape[0] and torch.any(normalized_sample_weight > 0):
                normalized_sample_weight = normalized_sample_weight.clamp_min(0.0)
                normalized_sample_weight = normalized_sample_weight / normalized_sample_weight.mean().clamp_min(1e-6)
            else:
                normalized_sample_weight = None

        if self.loss_reduce == "mean":
            if normalized_sample_weight is None:
                reduced_kendall_loss = kendall_loss.mean() * self.loss_scale
            else:
                per_sample_loss = kendall_loss.mean(dim=(1, 2, 3, 4))
                reduced_kendall_loss = (per_sample_loss * normalized_sample_weight).mean() * self.loss_scale
        elif self.loss_reduce == "sum":
            if normalized_sample_weight is None:
                reduced_kendall_loss = kendall_loss.sum(dim=1).mean() * self.loss_scale
            else:
                per_sample_loss = kendall_loss.sum(dim=1).mean(dim=(1, 2, 3))
                reduced_kendall_loss = (per_sample_loss * normalized_sample_weight).mean() * self.loss_scale
        else:
            raise ValueError(f"Invalid loss_reduce: {self.loss_reduce}")
        if normalized_sample_weight is not None:
            raw_weight = sample_weight.to(device=kendall_loss.device, dtype=kendall_loss.dtype).reshape(-1)
            output_batch["sample_weight_mean"] = raw_weight.mean()
            output_batch["sample_weight_max"] = raw_weight.max()

        if grpo_enabled:
            bc_anchor_loss = reduced_kendall_loss
            action_loss_per_sample = self._frame_loss_per_sample(kendall_loss, data_batch["action_latent_idx"])
            grpo_loss, grpo_metrics = self._compute_grpo_actor_loss_from_action_loss(
                action_loss_per_sample,
                data_batch,
            )
            reduced_kendall_loss = (
                float(self.config.grpo_actor_loss_weight) * grpo_loss
                + float(self.config.grpo_bc_anchor_weight) * bc_anchor_loss
            )
            output_batch.update(grpo_metrics)
            output_batch["grpo_bc_anchor_loss"] = bc_anchor_loss.detach()

        if (
            self.config.memory_counterfactual_loss_weight > 0
            and data_batch.get("memory_frame_negative") is not None
            and data_batch.get("memory_frame_latent_idx") is not None
        ):
            negative_condition = self._replace_condition_memory_frame(
                self._shallow_copy_condition(condition),
                data_batch["memory_frame_negative"],
                data_batch["memory_frame_latent_idx"],
            )
            negative_output_batch, negative_kendall_loss, _, _ = self.compute_loss_with_epsilon_and_sigma(
                x0_B_C_T_H_W.clone(),
                negative_condition,
                epsilon_B_C_T_H_W,
                sigma_B_T,
                action_chunk=data_batch["actions"],
                action_indices=data_batch["action_latent_idx"],
                proprio=data_batch["proprio"],
                current_proprio_indices=data_batch["current_proprio_latent_idx"],
                future_proprio=data_batch["future_proprio"],
                future_proprio_indices=data_batch["future_proprio_latent_idx"],
                future_wrist_image_indices=data_batch["future_wrist_image_latent_idx"],
                future_wrist_image2_indices=(
                    data_batch["future_wrist_image2_latent_idx"]
                    if "future_wrist_image2_latent_idx" in data_batch
                    else None
                ),
                future_image_indices=data_batch["future_image_latent_idx"],
                future_image2_indices=(
                    data_batch["future_image2_latent_idx"] if "future_image2_latent_idx" in data_batch else None
                ),
                rollout_data_mask=data_batch["rollout_data_mask"],
                world_model_sample_mask=data_batch["world_model_sample_mask"],
                value_function_sample_mask=data_batch["value_function_sample_mask"],
                value_function_return=data_batch["value_function_return"],
                value_indices=data_batch["value_latent_idx"],
                memory_frame=data_batch["memory_frame_negative"],
                memory_frame_indices=data_batch["memory_frame_latent_idx"],
            )
            positive_action_loss = self._frame_loss_per_sample(kendall_loss, data_batch["action_latent_idx"])
            negative_action_loss = self._frame_loss_per_sample(
                negative_kendall_loss, data_batch["action_latent_idx"]
            )
            counterfactual_loss = torch.relu(
                float(self.config.memory_counterfactual_margin) + positive_action_loss - negative_action_loss
            ).mean()
            reduced_kendall_loss = reduced_kendall_loss + (
                float(self.config.memory_counterfactual_loss_weight) * counterfactual_loss
            )
            output_batch["memory_counterfactual_loss"] = counterfactual_loss
            output_batch["memory_counterfactual_positive_action_loss"] = positive_action_loss.mean()
            output_batch["memory_counterfactual_negative_action_loss"] = negative_action_loss.mean()
            output_batch["memory_counterfactual_negative_action_mse_loss"] = negative_output_batch[
                "all_samples_action_mse_loss"
            ]

        adapter_state_positive_zero_enabled = (
            float(getattr(self.config, "adapter_state_positive_zero_loss_weight", 0.0)) > 0
            and bool(getattr(self.config, "adapter_state_conditioning_enabled", False))
            and (
                self.adapter_state_prefix is not None
                or self.adapter_state_adaln is not None
                or self.adapter_state_belief_crossattn is not None
            )
            and (data_batch.get("adapter_state") is not None or data_batch.get("adapter_state_tokens") is not None)
        )
        if adapter_state_positive_zero_enabled:
            zero_state_batch = self._make_zero_adapter_state_batch(data_batch)
            zero_state_condition = self._condition_with_adapter_state_batch(zero_state_batch, condition)
            with torch.no_grad():
                zero_state_output_batch, zero_state_kendall_loss, _, _ = self.compute_loss_with_epsilon_and_sigma(
                    x0_B_C_T_H_W.clone(),
                    zero_state_condition,
                    epsilon_B_C_T_H_W,
                    sigma_B_T,
                    action_chunk=data_batch["actions"],
                    action_indices=data_batch["action_latent_idx"],
                    proprio=data_batch["proprio"],
                    current_proprio_indices=data_batch["current_proprio_latent_idx"],
                    future_proprio=data_batch["future_proprio"],
                    future_proprio_indices=data_batch["future_proprio_latent_idx"],
                    future_wrist_image_indices=data_batch["future_wrist_image_latent_idx"],
                    future_wrist_image2_indices=(
                        data_batch["future_wrist_image2_latent_idx"]
                        if "future_wrist_image2_latent_idx" in data_batch
                        else None
                    ),
                    future_image_indices=data_batch["future_image_latent_idx"],
                    future_image2_indices=(
                        data_batch["future_image2_latent_idx"] if "future_image2_latent_idx" in data_batch else None
                    ),
                    rollout_data_mask=data_batch["rollout_data_mask"],
                    world_model_sample_mask=data_batch["world_model_sample_mask"],
                    value_function_sample_mask=data_batch["value_function_sample_mask"],
                    value_function_return=data_batch["value_function_return"],
                    value_indices=data_batch["value_latent_idx"],
                    memory_frame=data_batch.get("memory_frame"),
                    memory_frame_indices=data_batch.get("memory_frame_latent_idx"),
                )
            positive_action_loss = self._frame_loss_per_sample(kendall_loss, data_batch["action_latent_idx"])
            zero_action_loss = self._frame_loss_per_sample(
                zero_state_kendall_loss,
                data_batch["action_latent_idx"],
            ).detach()
            valid = None
            pz_weight = data_batch.get("adapter_state_positive_zero_weight")
            if pz_weight is not None:
                valid = pz_weight.to(device=positive_action_loss.device, dtype=positive_action_loss.dtype).reshape(-1)
            elif sample_weight is not None:
                valid = sample_weight.to(device=positive_action_loss.device, dtype=positive_action_loss.dtype).reshape(-1)
            if valid is not None and valid.numel() == positive_action_loss.numel() and torch.any(valid > 0):
                valid = valid.clamp_min(0.0)
            else:
                valid = torch.ones_like(positive_action_loss)
            valid_indicator = (valid > 0).to(dtype=positive_action_loss.dtype)
            hinge = torch.relu(
                float(getattr(self.config, "adapter_state_positive_zero_margin", 0.0))
                + positive_action_loss
                - zero_action_loss
            )
            adapter_state_positive_zero_loss = (hinge * valid).sum() / valid.sum().clamp_min(1.0)
            reduced_kendall_loss = reduced_kendall_loss + (
                float(self.config.adapter_state_positive_zero_loss_weight) * adapter_state_positive_zero_loss
            )
            improvement = zero_action_loss - positive_action_loss.detach()
            output_batch["adapter_state_positive_zero_loss"] = adapter_state_positive_zero_loss
            output_batch["adapter_state_positive_zero_correct_action_loss"] = (
                (positive_action_loss.detach() * valid).sum() / valid.sum().clamp_min(1.0)
            )
            output_batch["adapter_state_positive_zero_zero_action_loss"] = (
                (zero_action_loss * valid).sum() / valid.sum().clamp_min(1.0)
            )
            output_batch["adapter_state_positive_zero_action_improvement"] = (
                (improvement * valid).sum() / valid.sum().clamp_min(1.0)
            )
            output_batch["adapter_state_positive_zero_valid_rate"] = valid_indicator.mean()
            output_batch["adapter_state_positive_zero_weight_mean"] = valid.mean()
            output_batch["adapter_state_positive_zero_weight_max"] = valid.max()
            output_batch["adapter_state_positive_zero_zero_action_mse_loss"] = zero_state_output_batch[
                "all_samples_action_mse_loss"
            ]

        adapter_state_behavior_negative_enabled = (
            self.config.adapter_state_behavior_negative_loss_weight > 0
            and data_batch.get("adapter_state_negative_action") is not None
        )
        has_positive_adapter_state = (
            data_batch.get("adapter_state") is not None or data_batch.get("adapter_state_tokens") is not None
        )
        has_negative_adapter_state = (
            data_batch.get("adapter_state_negative") is not None
            or data_batch.get("adapter_state_tokens_negative") is not None
        )
        if (
            (
                self.config.adapter_state_counterfactual_loss_weight > 0
                or adapter_state_behavior_negative_enabled
            )
            and has_negative_adapter_state
            and has_positive_adapter_state
        ):
            negative_state_batch = dict(data_batch)
            if data_batch.get("adapter_state_negative") is not None:
                negative_state_batch["adapter_state"] = data_batch["adapter_state_negative"]
            if data_batch.get("adapter_state_tokens_negative") is not None:
                negative_state_batch["adapter_state_tokens"] = data_batch["adapter_state_tokens_negative"]
            if data_batch.get("adapter_state_token_mask_negative") is not None:
                negative_state_batch["adapter_state_token_mask"] = data_batch["adapter_state_token_mask_negative"]
            negative_state_text_condition = self.conditioner(negative_state_batch).edit_data_type(condition.data_type)
            negative_state_text_condition = self._apply_adapter_state_to_condition(
                negative_state_text_condition, negative_state_batch
            )
            _, negative_state_text_condition, _, _ = self.broadcast_split_for_model_parallelsim(
                None, negative_state_text_condition, None, None
            )
            negative_state_condition = self._shallow_copy_condition(condition)
            negative_state_condition.crossattn_emb = negative_state_text_condition.crossattn_emb
            negative_state_condition.padding_mask = negative_state_text_condition.padding_mask
            negative_state_condition.fps = negative_state_text_condition.fps
            negative_state_condition.belief_adaln_tokens = negative_state_text_condition.belief_adaln_tokens
            negative_state_condition.belief_adaln_token_mask = negative_state_text_condition.belief_adaln_token_mask
            negative_state_condition.belief_adaln_lora = negative_state_text_condition.belief_adaln_lora
            negative_state_condition.belief_crossattn_tokens = negative_state_text_condition.belief_crossattn_tokens
            negative_state_condition.belief_crossattn_token_mask = negative_state_text_condition.belief_crossattn_token_mask
            negative_state_condition.belief_crossattn_emb = negative_state_text_condition.belief_crossattn_emb
            if self.config.adapter_state_counterfactual_loss_weight > 0:
                negative_state_output_batch, negative_state_kendall_loss, _, _ = (
                    self.compute_loss_with_epsilon_and_sigma(
                        x0_B_C_T_H_W.clone(),
                        negative_state_condition,
                        epsilon_B_C_T_H_W,
                        sigma_B_T,
                        action_chunk=data_batch["actions"],
                        action_indices=data_batch["action_latent_idx"],
                        proprio=data_batch["proprio"],
                        current_proprio_indices=data_batch["current_proprio_latent_idx"],
                        future_proprio=data_batch["future_proprio"],
                        future_proprio_indices=data_batch["future_proprio_latent_idx"],
                        future_wrist_image_indices=data_batch["future_wrist_image_latent_idx"],
                        future_wrist_image2_indices=(
                            data_batch["future_wrist_image2_latent_idx"]
                            if "future_wrist_image2_latent_idx" in data_batch
                            else None
                        ),
                        future_image_indices=data_batch["future_image_latent_idx"],
                        future_image2_indices=(
                            data_batch["future_image2_latent_idx"] if "future_image2_latent_idx" in data_batch else None
                        ),
                        rollout_data_mask=data_batch["rollout_data_mask"],
                        world_model_sample_mask=data_batch["world_model_sample_mask"],
                        value_function_sample_mask=data_batch["value_function_sample_mask"],
                        value_function_return=data_batch["value_function_return"],
                        value_indices=data_batch["value_latent_idx"],
                        memory_frame=data_batch.get("memory_frame"),
                        memory_frame_indices=data_batch.get("memory_frame_latent_idx"),
                    )
                )
                positive_action_loss = self._frame_loss_per_sample(kendall_loss, data_batch["action_latent_idx"])
                negative_action_loss = self._frame_loss_per_sample(
                    negative_state_kendall_loss, data_batch["action_latent_idx"]
                )
                counterfactual_valid = None
                counterfactual_weight = data_batch.get("adapter_state_counterfactual_weight")
                if counterfactual_weight is not None:
                    counterfactual_valid = counterfactual_weight.to(
                        device=positive_action_loss.device,
                        dtype=positive_action_loss.dtype,
                    ).reshape(-1)
                if (
                    counterfactual_valid is None
                    or counterfactual_valid.numel() != positive_action_loss.numel()
                ):
                    counterfactual_valid = torch.ones_like(positive_action_loss)
                counterfactual_valid = counterfactual_valid.clamp_min(0.0)
                counterfactual_valid_indicator = (counterfactual_valid > 0).to(dtype=positive_action_loss.dtype)
                counterfactual_hinge = torch.relu(
                    float(self.config.adapter_state_counterfactual_margin)
                    + positive_action_loss
                    - negative_action_loss
                )
                adapter_state_counterfactual_loss = (
                    counterfactual_hinge * counterfactual_valid
                ).sum() / counterfactual_valid.sum().clamp_min(1.0)
                reduced_kendall_loss = reduced_kendall_loss + (
                    float(self.config.adapter_state_counterfactual_loss_weight) * adapter_state_counterfactual_loss
                )
                output_batch["adapter_state_counterfactual_loss"] = adapter_state_counterfactual_loss
                output_batch["adapter_state_counterfactual_positive_action_loss"] = (
                    positive_action_loss.detach() * counterfactual_valid
                ).sum() / counterfactual_valid.sum().clamp_min(1.0)
                output_batch["adapter_state_counterfactual_negative_action_loss"] = (
                    negative_action_loss.detach() * counterfactual_valid
                ).sum() / counterfactual_valid.sum().clamp_min(1.0)
                output_batch["adapter_state_counterfactual_valid_rate"] = counterfactual_valid_indicator.mean()
                output_batch["adapter_state_counterfactual_weight_mean"] = counterfactual_valid.mean()
                output_batch["adapter_state_counterfactual_negative_action_mse_loss"] = negative_state_output_batch[
                    "all_samples_action_mse_loss"
                ]

            if (
                adapter_state_behavior_negative_enabled
            ):
                negative_action_target = data_batch["adapter_state_negative_action"].to(
                    device=x0_B_C_T_H_W.device,
                    dtype=x0_B_C_T_H_W.dtype,
                )
                negative_behavior_output_batch, negative_behavior_kendall_loss, _, _ = (
                    self.compute_loss_with_epsilon_and_sigma(
                        x0_B_C_T_H_W.clone(),
                        negative_state_condition,
                        epsilon_B_C_T_H_W,
                        sigma_B_T,
                        action_chunk=negative_action_target,
                        action_indices=data_batch["action_latent_idx"],
                        proprio=data_batch["proprio"],
                        current_proprio_indices=data_batch["current_proprio_latent_idx"],
                        future_proprio=data_batch["future_proprio"],
                        future_proprio_indices=data_batch["future_proprio_latent_idx"],
                        future_wrist_image_indices=data_batch["future_wrist_image_latent_idx"],
                        future_wrist_image2_indices=(
                            data_batch["future_wrist_image2_latent_idx"]
                            if "future_wrist_image2_latent_idx" in data_batch
                            else None
                        ),
                        future_image_indices=data_batch["future_image_latent_idx"],
                        future_image2_indices=(
                            data_batch["future_image2_latent_idx"] if "future_image2_latent_idx" in data_batch else None
                        ),
                        rollout_data_mask=data_batch["rollout_data_mask"],
                        world_model_sample_mask=data_batch["world_model_sample_mask"],
                        value_function_sample_mask=data_batch["value_function_sample_mask"],
                        value_function_return=data_batch["value_function_return"],
                        value_indices=data_batch["value_latent_idx"],
                        memory_frame=data_batch.get("memory_frame"),
                        memory_frame_indices=data_batch.get("memory_frame_latent_idx"),
                    )
                )
                negative_behavior_action_loss = self._frame_loss_per_sample(
                    negative_behavior_kendall_loss,
                    data_batch["action_latent_idx"],
                )
                valid = data_batch.get("adapter_state_negative_action_valid")
                if valid is not None:
                    valid = valid.to(
                        device=negative_behavior_action_loss.device,
                        dtype=negative_behavior_action_loss.dtype,
                    ).reshape(-1)
                if valid is not None and valid.numel() == negative_behavior_action_loss.numel() and torch.any(valid > 0):
                    behavior_negative_loss = (
                        negative_behavior_action_loss * valid
                    ).sum() / valid.sum().clamp_min(1.0)
                    output_batch["adapter_state_behavior_negative_valid_rate"] = (valid > 0).to(
                        negative_behavior_action_loss.dtype
                    ).mean()
                else:
                    behavior_negative_loss = negative_behavior_action_loss.mean()
                reduced_kendall_loss = reduced_kendall_loss + (
                    float(self.config.adapter_state_behavior_negative_loss_weight) * behavior_negative_loss
                )
                output_batch["adapter_state_behavior_negative_loss"] = behavior_negative_loss
                output_batch["adapter_state_behavior_negative_action_mse_loss"] = negative_behavior_output_batch[
                    "all_samples_action_mse_loss"
                ]

        if self.config.memory_slot_success_loss_weight > 0 and data_batch.get("slot_success_label") is not None:
            slot_success_loss, slot_success_outputs = self._compute_memory_slot_success_loss(
                output_batch["model_pred"].x0,
                data_batch,
            )
            reduced_kendall_loss = reduced_kendall_loss + (
                float(self.config.memory_slot_success_loss_weight) * slot_success_loss
            )
            output_batch.update(slot_success_outputs)

        return output_batch, reduced_kendall_loss

    def _compute_memory_slot_success_loss(
        self,
        model_pred_x0: torch.Tensor,
        data_batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.memory_slot_success_head is None:
            raise RuntimeError("memory_slot_success_head is not initialized but memory_slot_success_loss_weight > 0")

        labels = data_batch["slot_success_label"].to(device=model_pred_x0.device, dtype=model_pred_x0.dtype).reshape(-1)
        valid_mask = labels >= 0
        if not torch.any(valid_mask):
            zero = model_pred_x0.sum() * 0.0
            nan = torch.tensor(float("nan"), device=model_pred_x0.device, dtype=model_pred_x0.dtype)
            return zero, {
                "memory_slot_success_loss": zero,
                "memory_slot_success_accuracy": nan,
                "memory_slot_success_positive_rate": nan,
                "memory_slot_success_mean_prob": nan,
            }

        features = slot_success_features_from_batch(model_pred_x0, data_batch)
        try:
            head_dtype = next(self.memory_slot_success_head.parameters()).dtype
        except StopIteration:
            head_dtype = features.dtype
        logits = self.memory_slot_success_head(features.to(dtype=head_dtype)).reshape(-1).to(dtype=labels.dtype)
        pos_weight = torch.tensor(
            float(self.config.memory_slot_success_pos_weight),
            device=model_pred_x0.device,
            dtype=model_pred_x0.dtype,
        )
        loss_per_sample = F.binary_cross_entropy_with_logits(
            logits[valid_mask],
            labels[valid_mask],
            pos_weight=pos_weight,
            reduction="none",
        )
        sample_weight = data_batch.get("sample_weight")
        if sample_weight is not None:
            weight = sample_weight.to(device=model_pred_x0.device, dtype=model_pred_x0.dtype).reshape(-1)[valid_mask]
            if weight.numel() == loss_per_sample.numel() and torch.any(weight > 0):
                weight = weight.clamp_min(0.0)
                weight = weight / weight.mean().clamp_min(1e-6)
                loss = (loss_per_sample * weight).mean()
            else:
                loss = loss_per_sample.mean()
        else:
            loss = loss_per_sample.mean()
        probs = torch.sigmoid(logits[valid_mask])
        pred = probs >= 0.5
        valid_labels = labels[valid_mask] >= 0.5
        accuracy = (pred == valid_labels).to(model_pred_x0.dtype).mean()
        return loss, {
            "memory_slot_success_loss": loss,
            "memory_slot_success_accuracy": accuracy,
            "memory_slot_success_positive_rate": labels[valid_mask].mean(),
            "memory_slot_success_mean_prob": probs.mean(),
        }

    def _compute_grpo_actor_loss_from_action_loss(
        self,
        action_loss_per_sample: torch.Tensor,
        data_batch: dict,
    ) -> tuple[torch.Tensor, dict]:
        valid = data_batch["grpo_valid"].to(
            device=action_loss_per_sample.device,
            dtype=torch.bool,
        ).reshape(-1)
        if not torch.any(valid):
            zero = action_loss_per_sample.mean() * 0.0
            return zero, {
                "grpo_actor_loss": zero.detach(),
                "grpo_valid_fraction": zero.detach(),
            }

        advantages = data_batch["grpo_advantage"].to(
            device=action_loss_per_sample.device,
            dtype=torch.float32,
        ).reshape(-1)
        old_logprob = data_batch["grpo_old_logprob"].to(
            device=action_loss_per_sample.device,
            dtype=torch.float32,
        ).reshape(-1)
        temperature = max(float(self.config.grpo_loss_temperature), 1e-6)

        # Diffusion surrogate: lower denoising loss means higher action likelihood.
        new_logprob = -action_loss_per_sample.to(torch.float32).reshape(-1) / temperature
        log_ratio = (new_logprob - old_logprob).clamp(min=-20.0, max=20.0)
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(
            ratio,
            1.0 - float(self.config.grpo_clip_ratio_low),
            1.0 + float(self.config.grpo_clip_ratio_high),
        )
        policy_loss1 = -advantages * ratio
        policy_loss2 = -advantages * clipped_ratio
        policy_loss = torch.maximum(policy_loss1, policy_loss2)

        clip_ratio_c = float(getattr(self.config, "grpo_clip_ratio_c", 0.0))
        dual_clip_mask = torch.zeros_like(valid, dtype=torch.bool)
        if clip_ratio_c > 1.0:
            policy_loss3 = torch.sign(advantages) * clip_ratio_c * advantages
            dual_clip_mask = policy_loss3.detach() < policy_loss.detach()
            policy_loss = torch.minimum(policy_loss, policy_loss3)

        valid_float = valid.to(policy_loss.dtype)
        denom = valid_float.sum().clamp_min(1.0)
        loss = (policy_loss * valid_float).sum() / denom
        clip_mask = (policy_loss1.detach() < policy_loss2.detach()) & valid
        clip_fraction = (clip_mask.to(torch.float32) * valid_float).sum() / denom
        dual_clip_fraction = (dual_clip_mask.to(torch.float32) * valid_float).sum() / denom
        log_ratio_mean = (log_ratio.detach() * valid_float).sum() / denom
        approx_kl = (((ratio.detach() - 1.0) - log_ratio.detach()) * valid_float).sum() / denom
        reward = data_batch.get("grpo_reward")
        reward_mean = (
            reward.to(device=action_loss_per_sample.device, dtype=torch.float32).reshape(-1)[valid].mean()
            if reward is not None
            else torch.tensor(float("nan"), device=action_loss_per_sample.device)
        )
        return loss, {
            "grpo_actor_loss": loss.detach(),
            "grpo_advantage_mean": advantages[valid].mean().detach(),
            "grpo_advantage_std": advantages[valid].std(unbiased=False).detach(),
            "grpo_reward_mean": reward_mean.detach(),
            "grpo_new_logprob_mean": new_logprob[valid].mean().detach(),
            "grpo_old_logprob_mean": old_logprob[valid].mean().detach(),
            "grpo_ratio_mean": ratio[valid].mean().detach(),
            "grpo_clip_fraction": clip_fraction.detach(),
            "grpo_dual_clip_fraction": dual_clip_fraction.detach(),
            "grpo_log_ratio_mean": log_ratio_mean.detach(),
            "grpo_approx_kl": approx_kl.detach(),
            "grpo_valid_fraction": valid.to(torch.float32).mean().detach(),
            "grpo_action_loss_proxy_mean": action_loss_per_sample.reshape(-1)[valid].mean().detach(),
        }

    @staticmethod
    def _frame_loss_per_sample(loss_B_C_T_H_W: torch.Tensor, frame_indices: torch.Tensor) -> torch.Tensor:
        batch_indices = torch.arange(loss_B_C_T_H_W.shape[0], device=loss_B_C_T_H_W.device)
        return loss_B_C_T_H_W[batch_indices, :, frame_indices, :, :].mean(dim=(1, 2, 3))

    @staticmethod
    def _replace_condition_memory_frame(
        condition: Text2WorldCondition, memory_frame: torch.Tensor, memory_frame_indices: torch.Tensor
    ) -> Text2WorldCondition:
        if hasattr(condition, "gt_frames") and condition.gt_frames is not None:
            condition.gt_frames = replace_latent_with_memory_frame(
                condition.gt_frames.clone(),
                memory_frame,
                memory_frame_indices=memory_frame_indices,
            )
        if (
            hasattr(condition, "condition_video_input_mask_B_C_T_H_W")
            and condition.condition_video_input_mask_B_C_T_H_W is not None
        ):
            batch_indices = torch.arange(memory_frame.shape[0], device=memory_frame.device)
            condition.condition_video_input_mask_B_C_T_H_W[
                batch_indices, :, memory_frame_indices, :, :
            ] = 1
        return condition

    def compute_loss_with_epsilon_and_sigma(
        self,
        x0_B_C_T_H_W: torch.Tensor,
        condition: Text2WorldCondition,
        epsilon_B_C_T_H_W: torch.Tensor,
        sigma_B_T: torch.Tensor,
        action_chunk: torch.Tensor,
        action_indices: torch.Tensor,
        proprio: torch.Tensor,
        current_proprio_indices: torch.Tensor,
        future_proprio: torch.Tensor,
        future_proprio_indices: torch.Tensor,
        future_wrist_image_indices: torch.Tensor,
        future_wrist_image2_indices: Optional[torch.Tensor],
        future_image_indices: torch.Tensor,
        future_image2_indices: Optional[torch.Tensor],
        rollout_data_mask: torch.Tensor,
        world_model_sample_mask: torch.Tensor,
        value_function_sample_mask: torch.Tensor,
        value_function_return: torch.Tensor,
        value_indices: torch.Tensor,
        memory_frame: Optional[torch.Tensor] = None,
        memory_frame_indices: Optional[torch.Tensor] = None,
    ):
        """
        NOTE (user): Modified to add action chunk prediction and future image prediction + action chunk loss logging.

        Compute loss given epsilon and sigma with policy-specific functionality.

        This method extends the base implementation to support:
        1. Latent injection for actions, proprioception, and values
        2. Loss masking for different prediction types (action, future state, value)
        3. Detailed per-component loss tracking

        Args:
            x0_B_C_T_H_W: image/video latent
            condition: text condition
            epsilon_B_C_T_H_W: noise
            sigma_B_T: noise level
            action_chunk: ground truth action chunk
            action_indices: indices for action latent frames
            proprio: current proprioception
            current_proprio_indices: indices for current proprio latent frames
            future_proprio: future proprioception
            future_proprio_indices: indices for future proprio latent frames
            future_wrist_image_indices: indices for future wrist image latent frames
            future_wrist_image2_indices: indices for future wrist image #2 latent frames
            future_image_indices: indices for future primary image latent frames
            future_image2_indices: indices for future secondary image latent frames
            rollout_data_mask: mask for rollout vs demo data
            world_model_sample_mask: mask for world model samples
            value_function_sample_mask: mask for value function samples
            value_function_return: ground truth value function returns
            value_indices: indices for value latent frames

        Returns:
            tuple: A tuple containing four elements:
                - dict: additional data that used to debug / logging / callbacks
                - Tensor 1: kendall loss,
                - Tensor 2: MSE loss,
                - Tensor 3: EDM loss
        """
        # NOTE (user): Action chunk, proprio, value injection
        # x0_B_C_T_H_W: (B, C', T', H', W')
        # x0_B_C_T_H_W is the VAE-encoded latent representing several input images (which may be in a different order than below):
        # - conditional frames (e.g., proprio, wrist camera image, primary image, optional history)
        # - future image(s) and proprio state to predict
        # - action chunk to predict (blank image)
        # - value function return (rewards-to-go) to predict (blank image)
        condition.orig_x0_B_C_T_H_W = x0_B_C_T_H_W.clone()  # Keep a backup of the original gt_frames
        batch_indices = torch.arange(x0_B_C_T_H_W.shape[0], device=x0_B_C_T_H_W.device)
        C_latent, H_latent, W_latent = x0_B_C_T_H_W.shape[1], x0_B_C_T_H_W.shape[3], x0_B_C_T_H_W.shape[4]
        # Action
        x0_B_C_T_H_W = replace_latent_with_action_chunk(
            x0_B_C_T_H_W,
            action_chunk,
            action_indices=action_indices,
        )
        # Proprio
        if torch.all(current_proprio_indices != -1):  # -1 indicates proprio is not used
            x0_B_C_T_H_W = replace_latent_with_proprio(
                x0_B_C_T_H_W,
                proprio,
                proprio_indices=current_proprio_indices,
            )
        # WAM memory frame from VLM-maintained persistent state
        if memory_frame is not None and memory_frame_indices is not None and torch.all(memory_frame_indices != -1):
            x0_B_C_T_H_W = replace_latent_with_memory_frame(
                x0_B_C_T_H_W,
                memory_frame,
                memory_frame_indices=memory_frame_indices,
            )
        # Future proprio
        if torch.all(future_proprio_indices != -1):  # -1 indicates future proprio is not used
            x0_B_C_T_H_W = replace_latent_with_proprio(
                x0_B_C_T_H_W,
                future_proprio,
                proprio_indices=future_proprio_indices,
            )
        # Value
        x0_B_C_T_H_W[batch_indices, :, value_indices, :, :] = (
            value_function_return.reshape(-1, 1, 1, 1).expand(-1, C_latent, H_latent, W_latent).to(x0_B_C_T_H_W.dtype)
        )

        # Get the mean and stand deviation of the marginal probability distribution.
        mean_B_C_T_H_W, std_B_T = self.sde.marginal_prob(x0_B_C_T_H_W, sigma_B_T)
        # Generate noisy observations
        xt_B_C_T_H_W = mean_B_C_T_H_W + epsilon_B_C_T_H_W * rearrange(std_B_T, "b t -> b 1 t 1 1")
        # make prediction
        model_pred = self.denoise(xt_B_C_T_H_W, sigma_B_T, condition)
        # loss weights for different noise levels
        weights_per_sigma_B_T = self.get_per_sigma_loss_weights(sigma=sigma_B_T)

        # Construct mask to support masking out loss (or scaling it by some multiplier) for different types of predictions
        B, T = x0_B_C_T_H_W.shape[0], x0_B_C_T_H_W.shape[2]
        final_mask_B_T = torch.ones((B, T), dtype=torch.long, device=sigma_B_T.device)  # All 1s mask initially

        # If using input masking for value prediction, mask out the loss for everything except the value prediction
        # This is necessary since otherwise the loss will be computed for all latent frames, not just the value prediction frame
        if (
            self.config.mask_current_state_action_for_value_prediction
            or self.config.mask_future_state_for_qvalue_prediction
        ):
            mask_B_T = torch.ones((B, T), dtype=torch.long, device=sigma_B_T.device)  # All 1s mask
            # Rollout value-function samples (rollout_data_mask == 1 and value_function_sample_mask == 1)
            value_idx_B = (
                ((rollout_data_mask == 1) & (value_function_sample_mask == 1)).to(torch.long).to(sigma_B_T.device)
            )
            if torch.any(value_idx_B):
                value_batch_indices = (
                    torch.nonzero(value_idx_B, as_tuple=False).squeeze(-1).to(torch.long).to(sigma_B_T.device)
                )
                # First set the mask to 0 for everything except the value prediction, but only do this for value prediction samples
                mask_B_T[value_batch_indices, :] = 0
                # Then set the mask to 1 for the value prediction
                mask_B_T[value_batch_indices, value_indices[value_batch_indices]] = 1
            final_mask_B_T = final_mask_B_T * mask_B_T

        # Build per-sample mask to select which frames contribute to loss
        # - Demo samples: only action prediction
        # - Rollout world-model samples: only future state (proprio, wrist image, primary image)
        # - Rollout value-function samples: only value prediction
        if self.config.mask_loss_for_action_future_state_prediction:
            B, T = x0_B_C_T_H_W.shape[0], x0_B_C_T_H_W.shape[2]
            mask_B_T = torch.zeros(
                (B, T), dtype=torch.long, device=sigma_B_T.device
            )  # All 0s mask, to be filled with 1s for the relevant timesteps
            # Demo samples (rollout_data_mask == 0)
            demo_idx_B = (rollout_data_mask == 0).to(torch.long).to(sigma_B_T.device)
            if torch.any(demo_idx_B):
                demo_batch_indices = (
                    torch.nonzero(demo_idx_B, as_tuple=False).squeeze(-1).to(torch.long).to(sigma_B_T.device)
                )
                mask_B_T[demo_batch_indices, action_indices[demo_batch_indices]] = 1
            # Rollout world-model samples (rollout_data_mask == 1 and world_model_sample_mask == 1)
            world_idx_B = (rollout_data_mask == 1) & (world_model_sample_mask == 1).to(torch.long).to(sigma_B_T.device)
            if torch.any(world_idx_B):
                world_batch_indices = (
                    torch.nonzero(world_idx_B, as_tuple=False).squeeze(-1).to(torch.long).to(sigma_B_T.device)
                )
                if torch.all(future_image_indices != -1):  # -1 indicates future image is not used
                    mask_B_T[world_batch_indices, future_image_indices[world_batch_indices]] = 1
                if future_image2_indices is not None and torch.all(
                    future_image2_indices != -1
                ):  # -1 indicates secondary image is not used
                    mask_B_T[world_batch_indices, future_image2_indices[world_batch_indices]] = 1
                if torch.all(future_wrist_image_indices != -1):  # -1 indicates future wrist image is not used
                    mask_B_T[world_batch_indices, future_wrist_image_indices[world_batch_indices]] = 1
                if future_wrist_image2_indices is not None and torch.all(
                    future_wrist_image2_indices != -1
                ):  # -1 indicates future wrist image #2 is not used
                    mask_B_T[world_batch_indices, future_wrist_image2_indices[world_batch_indices]] = 1
                if torch.all(future_proprio_indices != -1):  # -1 indicates future proprio is not used
                    mask_B_T[world_batch_indices, future_proprio_indices[world_batch_indices]] = 1
            # Rollout value-function samples (rollout_data_mask == 1 and value_function_sample_mask == 1)
            value_idx_B = (
                ((rollout_data_mask == 1) & (value_function_sample_mask == 1)).to(torch.long).to(sigma_B_T.device)
            )
            if torch.any(value_idx_B):
                value_batch_indices = (
                    torch.nonzero(value_idx_B, as_tuple=False).squeeze(-1).to(torch.long).to(sigma_B_T.device)
                )
                mask_B_T[value_batch_indices, value_indices[value_batch_indices]] = 1
            final_mask_B_T = final_mask_B_T * mask_B_T

        # Build per-sample mask to select which frames contribute to loss
        # - Demo samples: only action prediction + future state prediction
        # - Rollout world-model samples: only future state (proprio, wrist image, primary image)
        # - Rollout value-function samples: N/A (assert that we don't encounter any value function samples here)
        if self.config.mask_value_prediction_loss_for_policy_prediction:
            assert value_function_sample_mask.sum() == 0, (
                "No value function samples should be present when mask_value_prediction_loss_for_policy_prediction==True!"
            )
            B, T = x0_B_C_T_H_W.shape[0], x0_B_C_T_H_W.shape[2]
            mask_B_T = torch.zeros(
                (B, T), dtype=torch.long, device=sigma_B_T.device
            )  # All 0s mask, to be filled with 1s for the relevant timesteps
            # Demo samples (rollout_data_mask == 0)
            demo_idx_B = (rollout_data_mask == 0).to(torch.long).to(sigma_B_T.device)
            if torch.any(demo_idx_B):
                demo_batch_indices = (
                    torch.nonzero(demo_idx_B, as_tuple=False).squeeze(-1).to(torch.long).to(sigma_B_T.device)
                )
                mask_B_T[demo_batch_indices, action_indices[demo_batch_indices]] = 1
                if torch.all(future_image_indices != -1):  # -1 indicates future image is not used
                    mask_B_T[demo_batch_indices, future_image_indices[demo_batch_indices]] = 1
                if future_image2_indices is not None and torch.all(
                    future_image2_indices != -1
                ):  # -1 indicates secondary image is not used
                    mask_B_T[demo_batch_indices, future_image2_indices[demo_batch_indices]] = 1
                if torch.all(future_wrist_image_indices != -1):  # -1 indicates future wrist image is not used
                    mask_B_T[demo_batch_indices, future_wrist_image_indices[demo_batch_indices]] = 1
                if future_wrist_image2_indices is not None and torch.all(
                    future_wrist_image2_indices != -1
                ):  # -1 indicates future wrist image #2 is not used
                    mask_B_T[demo_batch_indices, future_wrist_image2_indices[demo_batch_indices]] = 1
                if torch.all(future_proprio_indices != -1):  # -1 indicates future proprio is not used
                    mask_B_T[demo_batch_indices, future_proprio_indices[demo_batch_indices]] = 1
            # Rollout world-model samples (rollout_data_mask == 1 and world_model_sample_mask == 1)
            world_idx_B = (rollout_data_mask == 1) & (world_model_sample_mask == 1).to(torch.long).to(sigma_B_T.device)
            if torch.any(world_idx_B):
                world_batch_indices = (
                    torch.nonzero(world_idx_B, as_tuple=False).squeeze(-1).to(torch.long).to(sigma_B_T.device)
                )
                if torch.all(future_image_indices != -1):  # -1 indicates future image is not used
                    mask_B_T[world_batch_indices, future_image_indices[world_batch_indices]] = 1
                if future_image2_indices is not None and torch.all(
                    future_image2_indices != -1
                ):  # -1 indicates secondary image is not used
                    mask_B_T[world_batch_indices, future_image2_indices[world_batch_indices]] = 1
                if torch.all(future_wrist_image_indices != -1):  # -1 indicates future wrist image is not used
                    mask_B_T[world_batch_indices, future_wrist_image_indices[world_batch_indices]] = 1
                if future_wrist_image2_indices is not None and torch.all(
                    future_wrist_image2_indices != -1
                ):  # -1 indicates future wrist image #2 is not used
                    mask_B_T[world_batch_indices, future_wrist_image2_indices[world_batch_indices]] = 1
                if torch.all(future_proprio_indices != -1):  # -1 indicates future proprio is not used
                    mask_B_T[world_batch_indices, future_proprio_indices[world_batch_indices]] = 1
            final_mask_B_T = final_mask_B_T * mask_B_T

        # If applicable, upweight the loss on the action predictions by a factor of `action_loss_multiplier`
        if self.config.action_loss_multiplier != 1:
            # Only upweight the loss on the action indices
            final_mask_B_T[batch_indices, action_indices] = final_mask_B_T[batch_indices, action_indices] * int(
                self.config.action_loss_multiplier
            )

        # extra loss mask for each sample, for example, human faces, hands
        pred_mse_B_C_T_H_W = (x0_B_C_T_H_W - model_pred.x0) ** 2
        edm_loss_B_C_T_H_W = pred_mse_B_C_T_H_W * rearrange(weights_per_sigma_B_T, "b t -> b 1 t 1 1")

        kendall_loss = edm_loss_B_C_T_H_W

        # Apply the loss mask to the loss
        if (
            self.config.mask_loss_for_action_future_state_prediction
            or self.config.mask_current_state_action_for_value_prediction
            or self.config.mask_future_state_for_qvalue_prediction
            or self.config.action_loss_multiplier != 1
        ):
            kendall_loss = kendall_loss * rearrange(final_mask_B_T, "b t -> b 1 t 1 1")

        # Get losses for future third-person image prediction
        if torch.all(future_image_indices != -1):  # -1 indicates future third-person image is not used
            batch_indices = torch.arange(x0_B_C_T_H_W.shape[0], device=x0_B_C_T_H_W.device)
            future_image_diff = (
                x0_B_C_T_H_W[batch_indices, :, future_image_indices, :, :]
                - model_pred.x0[batch_indices, :, future_image_indices, :, :]
            )
            future_image_diff_demo = future_image_diff[rollout_data_mask == 0]
            future_image_diff_world_model = future_image_diff[world_model_sample_mask == 1]
            future_image_diff_value_function = future_image_diff[value_function_sample_mask == 1]

            demo_sample_future_image_mse_loss = (future_image_diff_demo**2).mean()
            demo_sample_future_image_l1_loss = torch.abs(future_image_diff_demo).mean()
            world_model_sample_future_image_mse_loss = (future_image_diff_world_model**2).mean()
            world_model_sample_future_image_l1_loss = torch.abs(future_image_diff_world_model).mean()
            all_samples_future_image_mse_loss = (future_image_diff**2).mean()
            all_samples_future_image_l1_loss = torch.abs(future_image_diff).mean()
        else:
            # If not generating future third-person images, set all future image losses to nan
            demo_sample_future_image_mse_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            demo_sample_future_image_l1_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            world_model_sample_future_image_mse_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            world_model_sample_future_image_l1_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            all_samples_future_image_mse_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            all_samples_future_image_l1_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)

        # Get losses for future wrist image prediction
        if torch.all(future_wrist_image_indices != -1):  # -1 indicates future wrist image is not used
            future_wrist_image_diff = (
                x0_B_C_T_H_W[batch_indices, :, future_wrist_image_indices, :, :]
                - model_pred.x0[batch_indices, :, future_wrist_image_indices, :, :]
            )
            future_wrist_image_diff_demo = future_wrist_image_diff[rollout_data_mask == 0]
            future_wrist_image_diff_world_model = future_wrist_image_diff[world_model_sample_mask == 1]
            future_wrist_image_diff_value_function = future_wrist_image_diff[value_function_sample_mask == 1]

            demo_sample_future_wrist_image_mse_loss = (future_wrist_image_diff_demo**2).mean()
            demo_sample_future_wrist_image_l1_loss = torch.abs(future_wrist_image_diff_demo).mean()
            world_model_sample_future_wrist_image_mse_loss = (future_wrist_image_diff_world_model**2).mean()
            world_model_sample_future_wrist_image_l1_loss = torch.abs(future_wrist_image_diff_world_model).mean()
            all_samples_future_wrist_image_mse_loss = (future_wrist_image_diff**2).mean()
            all_samples_future_wrist_image_l1_loss = torch.abs(future_wrist_image_diff).mean()
        else:
            # If not generating future wrist images, set all future wrist image losses to nan
            demo_sample_future_wrist_image_mse_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            demo_sample_future_wrist_image_l1_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            world_model_sample_future_wrist_image_mse_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            world_model_sample_future_wrist_image_l1_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            all_samples_future_wrist_image_mse_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            all_samples_future_wrist_image_l1_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)

        # Get losses for future proprio prediction
        if torch.all(future_proprio_indices != -1):  # -1 indicates future proprio is not used
            future_proprio_diff = (
                x0_B_C_T_H_W[batch_indices, :, future_proprio_indices, :, :]
                - model_pred.x0[batch_indices, :, future_proprio_indices, :, :]
            )
            future_proprio_diff_demo = future_proprio_diff[rollout_data_mask == 0]
            future_proprio_diff_world_model = future_proprio_diff[world_model_sample_mask == 1]
            future_proprio_diff_value_function = future_proprio_diff[value_function_sample_mask == 1]

            demo_sample_future_proprio_mse_loss = (future_proprio_diff_demo**2).mean()
            demo_sample_future_proprio_l1_loss = torch.abs(future_proprio_diff_demo).mean()
            world_model_sample_future_proprio_mse_loss = (future_proprio_diff_world_model**2).mean()
            world_model_sample_future_proprio_l1_loss = torch.abs(future_proprio_diff_world_model).mean()
            all_samples_future_proprio_mse_loss = (future_proprio_diff**2).mean()
            all_samples_future_proprio_l1_loss = torch.abs(future_proprio_diff).mean()
        else:
            # If not generating future proprio, set all future proprio losses to nan
            demo_sample_future_proprio_mse_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            demo_sample_future_proprio_l1_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            world_model_sample_future_proprio_mse_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            world_model_sample_future_proprio_l1_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            all_samples_future_proprio_mse_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)
            all_samples_future_proprio_l1_loss = torch.tensor(float("nan"), device=x0_B_C_T_H_W.device)

        # Get losses for action prediction
        action_diff = (
            x0_B_C_T_H_W[batch_indices, :, action_indices, :, :] - model_pred.x0[batch_indices, :, action_indices, :, :]
        )
        action_diff_demo = action_diff[rollout_data_mask == 0]
        action_diff_world_model = action_diff[world_model_sample_mask == 1]
        demo_sample_action_mse_loss = (action_diff_demo**2).mean()
        demo_sample_action_l1_loss = torch.abs(action_diff_demo).mean()
        all_samples_action_mse_loss = (action_diff**2).mean()
        all_samples_action_l1_loss = torch.abs(action_diff).mean()

        # Get losses for value function prediction
        value_diff = (
            x0_B_C_T_H_W[batch_indices, :, value_indices, :, :] - model_pred.x0[batch_indices, :, value_indices, :, :]
        )
        value_diff_demo = value_diff[rollout_data_mask == 0]
        value_diff_world_model = value_diff[world_model_sample_mask == 1]
        value_diff_value_function = value_diff[value_function_sample_mask == 1]
        demo_sample_value_mse_loss = (value_diff_demo**2).mean()
        demo_sample_value_l1_loss = torch.abs(value_diff_demo).mean()
        world_model_sample_value_mse_loss = (value_diff_world_model**2).mean()
        world_model_sample_value_l1_loss = torch.abs(value_diff_world_model).mean()
        value_function_sample_value_mse_loss = (value_diff_value_function**2).mean()
        value_function_sample_value_l1_loss = torch.abs(value_diff_value_function).mean()
        all_samples_value_mse_loss = (value_diff**2).mean()
        all_samples_value_l1_loss = torch.abs(value_diff).mean()

        output_batch = {
            "x0": x0_B_C_T_H_W,
            "xt": xt_B_C_T_H_W,
            "sigma": sigma_B_T,
            "weights_per_sigma": weights_per_sigma_B_T,
            "condition": condition,
            "model_pred": model_pred,
            "mse_loss": pred_mse_B_C_T_H_W.mean(),
            "edm_loss": edm_loss_B_C_T_H_W.mean(),
            "edm_loss_per_frame": torch.mean(edm_loss_B_C_T_H_W, dim=[1, 3, 4]),
            # Demo sample losses
            "demo_sample_action_mse_loss": demo_sample_action_mse_loss,  # Main action loss for policy
            "demo_sample_action_l1_loss": demo_sample_action_l1_loss,  # Main action loss for policy
            "demo_sample_future_proprio_mse_loss": demo_sample_future_proprio_mse_loss,  # Auxiliary future state loss for policy
            "demo_sample_future_proprio_l1_loss": demo_sample_future_proprio_l1_loss,  # Auxiliary future state loss for policy
            "demo_sample_future_wrist_image_mse_loss": demo_sample_future_wrist_image_mse_loss,  # Auxiliary future state loss for policy
            "demo_sample_future_wrist_image_l1_loss": demo_sample_future_wrist_image_l1_loss,  # Auxiliary future state loss for policy
            "demo_sample_future_image_mse_loss": demo_sample_future_image_mse_loss,  # Auxiliary future state loss for policy
            "demo_sample_future_image_l1_loss": demo_sample_future_image_l1_loss,  # Auxiliary future state loss for policy
            "demo_sample_value_mse_loss": demo_sample_value_mse_loss,  # Auxiliary value loss for policy
            "demo_sample_value_l1_loss": demo_sample_value_l1_loss,  # Auxiliary value loss for policy
            # World model sample losses
            "world_model_sample_future_proprio_mse_loss": world_model_sample_future_proprio_mse_loss,  # Main future state loss for world model
            "world_model_sample_future_proprio_l1_loss": world_model_sample_future_proprio_l1_loss,  # Main future state loss for world model
            "world_model_sample_future_wrist_image_mse_loss": world_model_sample_future_wrist_image_mse_loss,  # Main future state loss for world model
            "world_model_sample_future_wrist_image_l1_loss": world_model_sample_future_wrist_image_l1_loss,  # Main future state loss for world model
            "world_model_sample_future_image_mse_loss": world_model_sample_future_image_mse_loss,  # Main future state loss for world model
            "world_model_sample_future_image_l1_loss": world_model_sample_future_image_l1_loss,  # Main future state loss for world model
            "world_model_sample_value_mse_loss": world_model_sample_value_mse_loss,  # Auxiliary value loss for world model
            "world_model_sample_value_l1_loss": world_model_sample_value_l1_loss,  # Auxiliary value loss for world model
            # Value function sample losses
            "value_function_sample_value_mse_loss": value_function_sample_value_mse_loss,  # Main loss for value function
            "value_function_sample_value_l1_loss": value_function_sample_value_l1_loss,  # Main loss for value function
            # All sample losses
            "all_samples_action_mse_loss": all_samples_action_mse_loss,
            "all_samples_action_l1_loss": all_samples_action_l1_loss,
            "all_samples_value_mse_loss": all_samples_value_mse_loss,
            "all_samples_value_l1_loss": all_samples_value_l1_loss,
        }
        return output_batch, kendall_loss, pred_mse_B_C_T_H_W, edm_loss_B_C_T_H_W

    def generate_samples_from_batch(
        self,
        data_batch: Dict,
        guidance: float = 1.5,
        seed: int = 1,
        state_shape: Tuple | None = None,
        n_sample: int | None = None,
        is_negative_prompt: bool = False,
        num_steps: int = 35,
        solver_option: COMMON_SOLVER_OPTIONS = "2ab",
        x_sigma_max: Optional[torch.Tensor] = None,
        sigma_max: float | None = None,
        use_variance_scale: bool = False,
        worker_id: int = 0,
        skip_vae_encoding: bool = False,
        previous_generated_latent: torch.Tensor = None,
        return_orig_clean_latent_frames: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate samples from the batch with Cosmos Policy extensions.

        Extended to support:
        - Variance scaling for increased diversity
        - Autoregressive generation (skip_vae_encoding, previous_generated_latent)
        - Returning original clean latent frames

        Args:
            data_batch (dict): raw data batch draw from the training data loader.
            guidance (float): guidance weights
            seed (int): random seed
            state_shape (tuple): shape of the state, default to data batch if not provided
            n_sample (int): number of samples to generate
            is_negative_prompt (bool): use negative prompt t5 in uncondition if true
            num_steps (int): number of steps for the diffusion process
            solver_option (str): differential equation solver option, default to "2ab"
            use_variance_scale (bool): use variance scale to increase diversity in outputs
            worker_id (int): worker id for random seed
            skip_vae_encoding (bool): Skip VAE encoding if True
            previous_generated_latent (torch.Tensor): Previous generated sample
            return_orig_clean_latent_frames (bool): Whether to return the clean latent frames
        """
        self._normalize_video_databatch_inplace(data_batch)
        self._augment_image_dim_inplace(data_batch)
        is_image_batch = self.is_image_batch(data_batch)
        input_key = self.input_image_key if is_image_batch else self.input_data_key
        if n_sample is None:
            n_sample = data_batch[input_key].shape[0]
        if state_shape is None:
            _T, _H, _W = data_batch[input_key].shape[-3:]
            state_shape = [
                self.config.state_ch,
                self.tokenizer.get_latent_num_frames(_T),
                _H // self.tokenizer.spatial_compression_factor,
                _W // self.tokenizer.spatial_compression_factor,
            ]

        if return_orig_clean_latent_frames:
            x0_fn, orig_clean_latent_frames = self.get_x0_fn_from_batch(
                data_batch,
                guidance,
                is_negative_prompt=is_negative_prompt,
                skip_vae_encoding=skip_vae_encoding,
                previous_generated_latent=previous_generated_latent,
                return_orig_clean_latent_frames=True,
            )
        else:
            x0_fn = self.get_x0_fn_from_batch(
                data_batch,
                guidance,
                is_negative_prompt=is_negative_prompt,
                skip_vae_encoding=skip_vae_encoding,
                previous_generated_latent=previous_generated_latent,
            )

        # NOTE (user): Add random variance scaling to increase diversity in outputs
        if use_variance_scale:
            torch.manual_seed(seed)
            sigma_max_variance_scale = torch.rand(1).item() * 2.0 + 1.0  # uniform between 1.0 and 3.0
            sigma_min_variance_scale = torch.rand(1).item() * 0.9 + 0.1  # uniform between 0.1 and 1.0
        else:
            sigma_max_variance_scale = 1.0
            sigma_min_variance_scale = 1.0

        # NOTE: FlowUniPC scheduler support (inherited from base, keeping for compatibility)
        if self.config.use_flowunipc_scheduler:
            # Use parent implementation for FlowUniPC
            return super().generate_samples_from_batch(
                data_batch,
                guidance,
                seed,
                state_shape,
                n_sample,
                is_negative_prompt,
                num_steps,
                solver_option,
                x_sigma_max,
                sigma_max,
                **kwargs,
            )

        if x_sigma_max is None:
            x_sigma_max = (
                misc.arch_invariant_rand(
                    (n_sample,) + tuple(state_shape),
                    torch.float32,
                    self.tensor_kwargs["device"],
                    seed,
                )
                * self.sde.sigma_max
                * sigma_max_variance_scale
            )

        if self.net.is_context_parallel_enabled:
            x_sigma_max = broadcast_split_tensor(
                x_sigma_max, seq_dim=2, process_group=self.get_context_parallel_group()
            )

        if sigma_max is None:
            sigma_max = self.sde.sigma_max
        samples = self.sampler(
            x0_fn,
            x_sigma_max,
            num_steps=num_steps,
            sigma_max=sigma_max * sigma_max_variance_scale,
            sigma_min=self.sde.sigma_min * sigma_min_variance_scale,
            solver_option=solver_option,
        )
        if self.net.is_context_parallel_enabled:
            samples = cat_outputs_cp(samples, seq_dim=2, cp_group=self.get_context_parallel_group())

        if return_orig_clean_latent_frames:
            return samples, orig_clean_latent_frames
        else:
            return samples

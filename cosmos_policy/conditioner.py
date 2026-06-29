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
Extended Conditioner classes for Cosmos Policy.

This module provides mutable (frozen=False) versions of condition dataclasses
and a modified GeneralConditioner that skips uncondition when all dropout rates are 0.

Conditions need to be mutable for Cosmos Policy since it modifies parts of the condition
objects during training.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, fields
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from cosmos_policy._src.predict2.conditioner import (
    AbstractEmbModel,
    DataType,
    broadcast_condition,
)
from cosmos_policy._src.predict2.conditioner import (
    GeneralConditioner as _GeneralConditioner,
)

# Mutable versions of condition dataclasses for Cosmos Policy
# These are redefined with frozen=False to allow modification of attributes after creation


@dataclass(frozen=False)
class BaseCondition(ABC):
    """
    Mutable version of BaseCondition for Cosmos Policy.

    Attributes:
        _is_broadcasted: Flag indicating if parallel broadcast splitting
            has been performed. This is an internal implementation detail.
    """

    _is_broadcasted: bool = False

    def to_dict(self, skip_underscore: bool = True) -> Dict[str, Any]:
        """Converts the condition to a dictionary.

        Returns:
            Dictionary containing the condition's fields and values.
        """
        return {f.name: getattr(self, f.name) for f in fields(self) if not (f.name.startswith("_") and skip_underscore)}

    @property
    def is_broadcasted(self) -> bool:
        return self._is_broadcasted

    def broadcast(self, process_group: torch.distributed.ProcessGroup) -> BaseCondition:
        """Broadcasts and splits the condition across the checkpoint parallelism group.
        For most condition, such as Text2WorldCondition, we do not need split.

        Args:
            process_group: The process group for broadcast and split

        Returns:
            A new BaseCondition instance with the broadcasted and split condition.
        """
        if self.is_broadcasted:
            return self
        return broadcast_condition(self, process_group)


@dataclass(frozen=False)
class Text2WorldCondition(BaseCondition):
    """Mutable version of Text2WorldCondition for Cosmos Policy."""

    crossattn_emb: Optional[torch.Tensor] = None
    data_type: DataType = DataType.VIDEO
    padding_mask: Optional[torch.Tensor] = None
    fps: Optional[torch.Tensor] = None
    # OVTSF belief/state side channel. These fields are intentionally separate
    # from crossattn_emb so belief does not masquerade as T5/text context.
    belief_adaln_tokens: Optional[torch.Tensor] = None
    belief_adaln_token_mask: Optional[torch.Tensor] = None
    belief_adaln_lora: Optional[torch.Tensor] = None
    belief_crossattn_tokens: Optional[torch.Tensor] = None
    belief_crossattn_token_mask: Optional[torch.Tensor] = None
    belief_crossattn_emb: Optional[torch.Tensor] = None

    def edit_data_type(self, data_type: DataType) -> Text2WorldCondition:
        """Edit the data type of the condition.

        Args:
            data_type: The new data type.

        Returns:
            A new Text2WorldCondition instance with the new data type.
        """
        kwargs = self.to_dict(skip_underscore=False)
        kwargs["data_type"] = data_type
        return type(self)(**kwargs)

    @property
    def is_video(self) -> bool:
        return self.data_type == DataType.VIDEO


class GeneralConditioner(_GeneralConditioner):
    """
    Extended GeneralConditioner for Cosmos Policy.

    Modifies get_condition_uncondition to skip uncondition generation when all dropout rates are 0,
    supporting always-conditional generation instead of CFG.
    """

    def get_condition_uncondition(
        self,
        data_batch: Dict,
    ) -> Tuple[Any, Any]:
        """
        NOTE (user): Modified to remove the "uncondition" since we are doing always-conditional generation instead of CFG.

        Processes the provided data batch to generate two sets of outputs: conditioned and unconditioned. This method
        manipulates the dropout rates of embedders to simulate two scenarios — one where all conditions are applied
        (conditioned), and one where they are removed or reduced to the minimum (unconditioned).

        This method first sets the dropout rates to zero for the conditioned scenario to fully apply the embedders' effects.
        For the unconditioned scenario, it sets the dropout rates to 1 (or to 0 if the initial unconditional dropout rate
        is insignificant) to minimize the embedders' influences, simulating an unconditioned generation.

        Parameters:
            data_batch (Dict): The input data batch that contains all necessary information for embedding processing. The
                            data is expected to match the required format and keys expected by the embedders.

        Returns:
            Tuple[Any, Any]: A tuple containing two condition:
                - The first one contains the outputs with all embedders fully applied (conditioned outputs).
                - The second one contains the outputs with embedders minimized or not applied (unconditioned outputs).
        """
        cond_dropout_rates, dropout_rates = {}, {}
        for emb_name, embedder in self.embedders.items():
            cond_dropout_rates[emb_name] = 0.0
            dropout_rates[emb_name] = 1.0 if embedder.dropout_rate > 1e-4 else 0.0

        if cond_dropout_rates == dropout_rates:
            # NOTE (user): If all dropout rates are 0, then we don't need to use uncondition
            condition: Any = self(data_batch, override_dropout_rate=cond_dropout_rates)
            un_condition = None
        else:
            condition: Any = self(data_batch, override_dropout_rate=cond_dropout_rates)
            un_condition: Any = self(data_batch, override_dropout_rate=dropout_rates)

        return condition, un_condition


class StateTextPrefixAttr(AbstractEmbModel):
    """Inject adapter state into WAM cross-attention without changing token count.

    The first memory-frame implementation inserted a separate latent temporal
    frame, which shifts the action/future/value frame indices.  This embedder
    keeps the original Cosmos latent layout and conditions the WAM by adding a
    small learned state prefix delta to the existing T5 text embeddings.

    With ``gate_init=0`` the output is exactly the input text embedding, so the
    official base policy can be loaded and evaluated without an immediate
    distribution shift.
    """

    def __init__(
        self,
        input_key: list[str],
        state_dim: int = 36,
        num_prefix_tokens: int = 8,
        token_dim: int = 1024,
        hidden_dim: int = 512,
        dropout_rate: float = 0.0,
        gate_init: float = 0.0,
        zero_init_output: bool = False,
        zero_preserve: bool = False,
        zero_preserve_eps: float = 1e-8,
        token_placement: str = "leading",
        **_unused_kwargs: object,
    ) -> None:
        super().__init__()
        if len(input_key) != 2:
            raise ValueError("StateTextPrefixAttr expects input_key=['t5_text_embeddings', 'adapter_state']")
        self._input_key = input_key
        self._dropout_rate = dropout_rate
        self.state_dim = int(state_dim)
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.zero_preserve = bool(zero_preserve)
        self.zero_preserve_eps = float(zero_preserve_eps)
        if token_placement not in {"leading", "padding"}:
            raise ValueError("token_placement must be 'leading' or 'padding'")
        self.token_placement = token_placement
        self.norm = nn.LayerNorm(self.state_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_prefix_tokens * self.token_dim),
        )
        if zero_init_output:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        # FSDP fully_shard does not support 0-D parameters. Keep this as a
        # single-element vector for compatibility with sharded training.
        self.gate = nn.Parameter(torch.full((1,), float(gate_init), dtype=torch.float32))

    def random_dropout_input(
        self,
        in_tensor: torch.Tensor | None,
        dropout_rate: Optional[float] = None,
        key: Optional[str] = None,
    ) -> torch.Tensor | None:
        if in_tensor is None:
            return None
        if key is not None and "t5_text_embeddings" in key:
            return in_tensor
        dropout_rate = self.dropout_rate if dropout_rate is None else dropout_rate
        if dropout_rate <= 0:
            return in_tensor
        keep = torch.bernoulli(
            (1.0 - float(dropout_rate)) * torch.ones(in_tensor.shape[0], device=in_tensor.device)
        ).to(dtype=in_tensor.dtype)
        return in_tensor * keep.view(-1, *([1] * (in_tensor.ndim - 1)))

    def forward(self, text_embeddings: torch.Tensor, adapter_state: torch.Tensor | None) -> dict[str, torch.Tensor]:
        if adapter_state is None:
            return {"crossattn_emb": text_embeddings}
        if adapter_state.ndim == 1:
            adapter_state = adapter_state.unsqueeze(0)
        if adapter_state.shape[-1] != self.state_dim:
            raise ValueError(f"Expected adapter_state dim {self.state_dim}, got {adapter_state.shape[-1]}")
        if text_embeddings.shape[-1] != self.token_dim:
            raise ValueError(f"Expected text token dim {self.token_dim}, got {text_embeddings.shape[-1]}")
        if text_embeddings.shape[1] < self.num_prefix_tokens:
            raise ValueError(
                f"Need at least {self.num_prefix_tokens} text tokens, got {text_embeddings.shape[1]}"
            )

        state = adapter_state.to(device=text_embeddings.device, dtype=torch.float32)
        if state.shape[0] != text_embeddings.shape[0]:
            if state.shape[0] != 1:
                raise ValueError(
                    f"adapter_state batch {state.shape[0]} does not match text batch {text_embeddings.shape[0]}"
                )
            state = state.expand(text_embeddings.shape[0], -1)
        delta = self.mlp(self.norm(state)).reshape(-1, self.num_prefix_tokens, self.token_dim)
        if self.zero_preserve:
            present = (torch.linalg.vector_norm(state, dim=-1, keepdim=True) > self.zero_preserve_eps).to(
                dtype=delta.dtype
            )
            delta = delta * present.view(-1, 1, 1)
        delta = (self.gate.to(dtype=delta.dtype) * delta).to(dtype=text_embeddings.dtype)
        conditioned = text_embeddings.clone()
        if self.token_placement == "leading":
            conditioned[:, : self.num_prefix_tokens, :] = conditioned[:, : self.num_prefix_tokens, :] + delta
        else:
            indices = self._padding_token_indices(text_embeddings)
            scatter_index = indices.unsqueeze(-1).expand(-1, -1, self.token_dim)
            conditioned.scatter_add_(dim=1, index=scatter_index, src=delta)
        return {"crossattn_emb": conditioned}

    def _padding_token_indices(self, text_embeddings: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = text_embeddings.shape
        if seq_len < self.num_prefix_tokens:
            raise ValueError(
                f"Need at least {self.num_prefix_tokens} text tokens, got {seq_len}"
            )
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
            rows.append(candidates[: self.num_prefix_tokens] if candidates.numel() >= self.num_prefix_tokens else fallback)
        return torch.stack(rows, dim=0)

    def details(self) -> str:
        return (
            "Output key: [crossattn_emb] with state-conditioned text prefix "
            f"(state_dim={self.state_dim}, num_prefix_tokens={self.num_prefix_tokens}, "
            f"placement={self.token_placement}, gate={self.gate.item():.4g})"
        )


class VideoConditioner(GeneralConditioner):
    """VideoConditioner using mutable Text2WorldCondition for Cosmos Policy."""

    def forward(
        self,
        batch: Dict,
        override_dropout_rate: Optional[Dict[str, float]] = None,
    ) -> Text2WorldCondition:
        output = super()._forward(batch, override_dropout_rate)
        return Text2WorldCondition(**output)

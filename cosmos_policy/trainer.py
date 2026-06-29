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
Extended Trainer for Cosmos Policy with epoch tracking.

This trainer extends the base ImaginaireTrainer to add:
- Epoch tracking and sampler epoch setting for proper distributed sampling
"""

import signal
import os

import torch
import torch.utils.data
from torch.distributed._tensor.api import DTensor

from cosmos_policy._src.imaginaire.model import ImaginaireModel
from cosmos_policy._src.imaginaire.trainer import ImaginaireTrainer
from cosmos_policy._src.imaginaire.utils import distributed, log, misc
from cosmos_policy._src.imaginaire.utils.fsdp_helper import hsdp_device_mesh
from cosmos_policy._src.imaginaire.utils.profiling import maybe_enable_memory_snapshot, maybe_enable_profiling


class CosmosPolicyTrainer(ImaginaireTrainer):
    """
    Extended Trainer for Cosmos Policy.

    Adds special handling for:
    - Epoch tracking to properly set dataloader sampler epochs (needed for distributed training)
    - Simplified initial validation check (removes run_validation_on_start requirement)
    """

    def __init__(self, config):
        super().__init__(config)

    @staticmethod
    def _load_pt_state_dict(path: str) -> dict:
        try:
            state_dict = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except TypeError:
            state_dict = torch.load(path, map_location="cpu")
        if isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]
        elif isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        if not isinstance(state_dict, dict):
            raise TypeError(f"Expected a state_dict-like checkpoint at {path}, got {type(state_dict)}")
        return state_dict

    @staticmethod
    def _model_has_dtensor_params(model: torch.nn.Module) -> bool:
        return any(isinstance(param, DTensor) for param in model.parameters())

    @staticmethod
    def _ema_params_and_buffers_to_ignore(model: torch.nn.Module) -> set[str]:
        ignored: set[str] = set()
        if hasattr(model, "net_ema") and model.net_ema is not None:
            for param_name, _ in model.net_ema.named_parameters():
                ignored.add(f"net_ema.{param_name}")
            for buffer_name, _ in model.net_ema.named_buffers():
                ignored.add(f"net_ema.{buffer_name}")
        return ignored

    @staticmethod
    def _copy_net_to_ema(model: torch.nn.Module) -> None:
        if not hasattr(model, "net") or not hasattr(model, "net_ema") or model.net_ema is None:
            return
        if hasattr(model, "net_ema_worker") and hasattr(model.net_ema_worker, "copy_to"):
            model.net_ema_worker.copy_to(src_model=model.net, tgt_model=model.net_ema)
        else:
            model.net_ema.load_state_dict(model.net.state_dict(), strict=False)

    def _load_local_pt_model_weights_for_finetune(self, model: ImaginaireModel, checkpoint_load_path: str) -> None:
        if self._model_has_dtensor_params(model):
            raise RuntimeError(
                "Cannot directly load a consolidated .pt checkpoint into an already-FSDP-sharded DTensor model. "
                "Use cosmos_policy.scripts.train so FSDP is deferred until after .pt loading, or set "
                "COSMOS_DEFER_FSDP_FOR_PT_LOAD=true."
            )

        load_result = None
        if distributed.is_rank0():
            log.info(f"Loading local .pt model weights for finetune: {checkpoint_load_path}")
            state_dict = self._load_pt_state_dict(checkpoint_load_path)
            load_result = model.load_state_dict(state_dict, strict=False)
            if load_result is not None:
                missing = [key for key in load_result.missing_keys if not key.startswith("net_ema.")]
                unexpected = list(load_result.unexpected_keys)
                if missing:
                    log.warning(f"Missing checkpoint keys after .pt load: {missing[:20]}... (showing first 20)")
                if unexpected:
                    log.warning(f"Unexpected checkpoint keys after .pt load: {unexpected[:20]}... (showing first 20)")
            del state_dict
            torch.cuda.empty_cache()

        ignored_ema = self._ema_params_and_buffers_to_ignore(model)
        distributed.sync_model_states(model, src=0, params_and_buffers_to_ignore=ignored_ema)
        self._copy_net_to_ema(model)
        del load_result

    def _maybe_apply_deferred_fsdp(self, model: ImaginaireModel) -> ImaginaireModel:
        deferred_shard_size = int(os.environ.get("COSMOS_DEFER_FSDP_SHARD_SIZE", "0") or 0)
        if self.config.trainer.distributed_parallelism != "fsdp" or deferred_shard_size <= 1:
            return model
        if not hasattr(model, "apply_fsdp") or not callable(model.apply_fsdp):
            raise AttributeError(
                "Model does not implement apply_fsdp(); cannot defer FSDP after consolidated .pt loading."
            )
        log.info(f"Applying deferred FSDP after .pt load with fsdp_shard_size={deferred_shard_size}.")
        object.__setattr__(model.config, "fsdp_shard_size", deferred_shard_size)
        object.__setattr__(self.config.model.config, "fsdp_shard_size", deferred_shard_size)
        fsdp_device_mesh = hsdp_device_mesh(sharding_group_size=deferred_shard_size)
        model.fsdp_device_mesh = fsdp_device_mesh
        model.apply_fsdp(fsdp_device_mesh)
        return model

    def train(
        self,
        model: ImaginaireModel,
        dataloader_train: torch.utils.data.DataLoader,
        dataloader_val: torch.utils.data.DataLoader,
    ) -> None:
        """The training function.

        Args:
            model (ImaginaireModel): The PyTorch model.
            dataloader_train (torch.utils.data.DataLoader): The training data loader.
            dataloader_val (torch.utils.data.DataLoader): The validation data loader.
        """
        # Leaving this for backward compability for now, but we can think about moving this to model.on_train_start for all models.
        model = model.to("cuda", memory_format=self.config.trainer.memory_format)  # type: ignore
        model.on_train_start(self.config.trainer.memory_format)

        checkpoint_load_path = str(self.config.checkpoint.load_path or "")
        local_pt_finetune = checkpoint_load_path.endswith(".pt") and not self.config.checkpoint.load_training_state
        iteration = 0
        if local_pt_finetune:
            self._load_local_pt_model_weights_for_finetune(model, checkpoint_load_path)
            model = self._maybe_apply_deferred_fsdp(model)

        # Initialize the optimizer, scheduler, and grad_scaler.
        self.callbacks.on_optimizer_init_start()
        optimizer, scheduler = model.init_optimizer_scheduler(self.config.optimizer, self.config.scheduler)
        grad_scaler = torch.amp.GradScaler("cuda", **self.config.trainer.grad_scaler_args)
        self.callbacks.on_optimizer_init_end()
        # Load the model checkpoint and get the starting iteration number.
        if not local_pt_finetune:
            iteration = self.checkpointer.load(model, optimizer, scheduler, grad_scaler)
        grad_accum_iter = 0
        log.critical(f"Distributed parallelism mode: {self.config.trainer.distributed_parallelism}")
        if self.config.trainer.distributed_parallelism == "ddp":
            # Create a DDP model wrapper.
            model_ddp = distributed.parallel_model_wrapper(self.config.trainer.ddp, model)
        elif self.config.trainer.distributed_parallelism == "fsdp":
            model_ddp = model
        else:
            raise ValueError(f"Unknown distributed parallelism mode: {self.config.trainer.distributed_parallelism}")

        log.info("Starting training...")
        self.callbacks.on_train_start(model, iteration=iteration)
        # Initial validation.
        if self.config.trainer.run_validation and iteration == 0 and self.config.trainer.run_validation_on_start:
            self.validate(model, dataloader_val, iteration=iteration)
        _end_training = False
        with (
            maybe_enable_profiling(self.config, global_step=iteration) as torch_profiler,
            maybe_enable_memory_snapshot(self.config, global_step=iteration) as memory_profiler,
        ):
            epoch = 0
            while True:
                dataloader_train.sampler.set_epoch(epoch)
                dataloader_train_iter = iter(dataloader_train)
                while True:
                    self.callbacks.on_before_dataloading(iteration)
                    try:
                        with (
                            self.training_timer("dataloader_train"),
                            self.straggler_detector.profile_section(
                                "dataloading",
                                self.config.trainer.straggler_detection.analyze_dataloading,
                                profile_cuda=False,
                            ),
                        ):
                            data_batch = next(dataloader_train_iter)
                    except StopIteration:
                        break
                    finally:
                        self.callbacks.on_after_dataloading(iteration)
                    # If max_iter is reached, exit the training loop.
                    if iteration >= self.config.trainer.max_iter:
                        _end_training = True
                        break
                    # Move all tensors in the data batch to GPU device.
                    data_batch = misc.to(data_batch, device="cuda")
                    # The actual training step.
                    self.callbacks.on_training_step_start(model, data_batch, iteration=iteration)
                    self.callbacks.on_training_step_batch_start(model, data_batch, iteration=iteration)
                    if not model.training:
                        model_ddp.train()
                    assert model_ddp.training, "model_ddp is not in training mode."
                    assert model.training, "model is not in training mode."
                    output_batch, loss, grad_accum_iter = self.training_step(
                        model_ddp,
                        optimizer,
                        scheduler,
                        grad_scaler,
                        data_batch,
                        iteration=iteration,
                        grad_accum_iter=grad_accum_iter,
                    )
                    self.callbacks.on_training_step_batch_end(
                        model, data_batch, output_batch, loss, iteration=iteration
                    )
                    # If the gradients are still being accumulated, continue to load the next training batch.
                    if grad_accum_iter != 0:
                        continue
                    # Do the following when an actual optimizer (update) step has been made.
                    iteration += 1
                    # Save checkpoint.
                    if iteration % self.config.checkpoint.save_iter == 0:
                        self.checkpointer.save(model, optimizer, scheduler, grad_scaler, iteration=iteration)
                    self.callbacks.on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
                    # Validation.
                    if self.config.trainer.run_validation and iteration % self.config.trainer.validation_iter == 0:
                        self.validate(model, dataloader_val, iteration=iteration)
                    # This iteration is successful; reset the timeout signal.
                    signal.alarm(self.config.trainer.timeout_period)
                    self.straggler_detector.generate_report(iteration)
                    if torch_profiler:
                        torch_profiler.step()
                    if memory_profiler:
                        memory_profiler.step()
                epoch += 1
                if _end_training:
                    break
        log.success("Done with training.")
        skip_final_checkpoint = os.environ.get("COSMOS_SKIP_FINAL_CHECKPOINT", "false").lower() == "true"
        if skip_final_checkpoint:
            log.info("Skipping final checkpoint because COSMOS_SKIP_FINAL_CHECKPOINT=true.")
        elif iteration % self.config.checkpoint.save_iter != 0:
            self.checkpointer.save(model, optimizer, scheduler, grad_scaler, iteration=iteration)
        self.callbacks.on_train_end(model, iteration=iteration)
        self.checkpointer.finalize()
        distributed.barrier()
        self.callbacks.on_app_end()

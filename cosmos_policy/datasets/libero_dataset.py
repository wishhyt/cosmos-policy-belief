# -----------------------------------------------------------------------------
# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# This codebase constitutes NVIDIA proprietary technology and is strictly
# confidential. Any unauthorized reproduction, distribution, or disclosure
# of this code, in whole or in part, outside NVIDIA is strictly prohibited
# without prior written consent.
#
# For inquiries regarding the use of this code in other NVIDIA proprietary
# projects, please contact the Deep Imagination Research Team at
# dir@exchange.nvidia.com.
# -----------------------------------------------------------------------------

"""
LIBERO simulation benchmark task suites dataloader.

Run this command to print a few samples from the LIBERO dataset:
    python -m cosmos_policy.datasets.libero_dataset
"""

import os
import pickle
import random
import json
from collections import OrderedDict, defaultdict

import h5py
import imageio
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from cosmos_policy.models.memory_slot_success import slot_success_label_from_manifest_row
from cosmos_policy.datasets.dataset_common import (
    build_rollout_step_index_mapping,
    calculate_epoch_structure,
    compute_monte_carlo_returns,
    determine_sample_type,
    get_action_chunk_with_padding,
    load_or_compute_dataset_statistics,
    load_or_compute_post_normalization_statistics,
)
from cosmos_policy.datasets.dataset_utils import (
    calculate_dataset_statistics,
    decode_jpeg_bytes_dataset,
    decode_single_jpeg_frame,
    get_hdf5_files,
    preprocess_image,
    rescale_data,
    rescale_episode_data,
)
from cosmos_policy.utils.utils import duplicate_array

# Set floating point precision to 3 decimal places and disable line wrapping
np.set_printoptions(precision=3, linewidth=np.inf)


class LazyHDF5SequenceImageArray:
    """Index a concatenated RoboMemArena subtask image sequence without loading it all."""

    def __init__(self, sequence: list[dict], image_kind: str, default_demo_key: str = "demo_0"):
        self.entries = []
        self.total_length = 0
        self.image_kind = image_kind
        for item in sequence:
            if not isinstance(item, dict):
                continue
            hdf5_path = os.path.normpath(str(item.get("hdf5_path", "")))
            demo_key = str(item.get("demo_key", default_demo_key))
            length = int(item.get("length", 0))
            if length <= 0:
                with h5py.File(hdf5_path, "r") as handle:
                    length = int(handle[f"data/{demo_key}/actions"].shape[0])
            self.entries.append((self.total_length, self.total_length + length, hdf5_path, demo_key))
            self.total_length += length
        if self.total_length <= 0:
            raise RuntimeError("LazyHDF5SequenceImageArray received an empty sequence.")

    def __len__(self):
        return self.total_length

    def _locate(self, idx: int) -> tuple[str, str, int]:
        idx = int(idx)
        if idx < 0:
            idx += self.total_length
        if idx < 0 or idx >= self.total_length:
            raise IndexError(idx)
        for start, end, hdf5_path, demo_key in self.entries:
            if start <= idx < end:
                return hdf5_path, demo_key, idx - start
        raise IndexError(idx)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            indices = range(*idx.indices(self.total_length))
            return np.stack([self[i] for i in indices], axis=0)
        hdf5_path, demo_key, local_idx = self._locate(idx)
        with h5py.File(hdf5_path, "r") as handle:
            obs_group = handle[f"data/{demo_key}/obs"]
            if self.image_kind == "agentview":
                if "agentview_rgb" in obs_group:
                    return obs_group["agentview_rgb"][local_idx]
                if "agentview_rgb_jpeg" in obs_group:
                    return decode_single_jpeg_frame(obs_group["agentview_rgb_jpeg"][local_idx])
            else:
                if "eye_in_hand_rgb" in obs_group:
                    return obs_group["eye_in_hand_rgb"][local_idx]
                if "eye_in_hand_rgb_jpeg" in obs_group:
                    return decode_single_jpeg_frame(obs_group["eye_in_hand_rgb_jpeg"][local_idx])
        raise KeyError(f"Could not find {self.image_kind} image in {hdf5_path}:{demo_key}")


class LIBERODataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        chunk_size: int = 8,
        final_image_size: int = 224,
        t5_text_embeddings_path: str = "",
        normalize_images=False,
        normalize_actions=True,
        normalize_proprio=True,
        use_image_aug: bool = True,
        use_stronger_image_aug: bool = True,
        use_wrist_images: bool = True,
        use_third_person_images: bool = True,
        use_proprio: bool = True,
        use_memory_frame: bool = False,
        use_adapter_state: bool = False,
        adapter_state_dim: int = 36,
        use_adapter_state_tokens: bool = False,
        adapter_state_max_tokens: int = 32,
        adapter_state_token_feature_dim: int = 64,
        memory_frame_manifest_path: str = "",
        memory_frame_variant: str = "correct",
        memory_frame_dim: int = 32,
        memory_frame_missing_policy: str = "error",
        memory_frame_filter_samples: bool = True,
        memory_manifest_sample_mode: bool = False,
        memory_manifest_lazy_load: bool = False,
        memory_manifest_policy_sample_prob: float = 1.0,
        memory_manifest_world_sample_prob: float = 0.0,
        memory_manifest_value_sample_prob: float = 0.0,
        memory_manifest_value_mode: str = "mc_return",
        lazy_episode_cache_size: int = 8,
        memory_text_field: str = "",
        return_memory_frame_negative: bool = False,
        memory_frame_negative_variant: str = "shuffled",
        num_duplicates_per_image: int = 4,
        rollout_data_dir: str = "",
        demonstration_sampling_prob: float = 0.5,
        success_rollout_sampling_prob: float = 0.5,
        treat_success_rollouts_as_demos: bool = False,
        return_value_function_returns: bool = True,
        gamma: float = 0.99,
    ):
        """
        Initialize LIBERO dataset for training.

        Args:
            data_dir (str): Path to directory containing LIBERO task suite HDF5 files
            chunk_size (int): Action chunk size
            final_image_size (int): Target size for resized images (square), defaults to 224
            t5_text_embeddings_path (str): Path to precomputed T5 text embeddings dictionary (key: instruction, val: embedding)
            num_images_per_sample (int): Number of images to return per sample
            normalize_images (bool): Whether to normalize the images and return as torch.float32
            normalize_actions (bool): Whether to normalize the actions
            normalize_proprio (bool): Whether to normalize the proprioceptive state
            use_image_aug (bool): Whether to apply image augmentations
            use_stronger_image_aug (bool): Whether to apply stronger image augmentations
            use_wrist_images (bool): If True, loads wrist-mounted camera images
            use_third_person_images (bool): If True, loads third-person images
            use_proprio (bool): If True, adds proprio to image observations
            num_duplicates_per_image (int): Number of times to duplicate each image (so that each type of image fills 1 latent frame when encoded with the tokenizer)
            rollout_data_dir (str): Path to directory containing rollout data (if provided, will load rollout data in addition to base dataset)
            demonstration_sampling_prob (float): Probability of sampling from demonstration data instead of rollout data
            success_rollout_sampling_prob (float): Probability of sampling from success rollout data instead of failure rollout data
            treat_success_rollouts_as_demos (bool): If True, copy successful rollout episodes into demonstration dataset (self.data)
            return_value_function_returns (bool): If True, returns value function returns for rollout episodes
            gamma (float): Discount factor for value function returns
        """
        self.data_dir = data_dir
        self.chunk_size = chunk_size
        self.final_image_size = final_image_size
        self.t5_text_embeddings_path = t5_text_embeddings_path
        self.normalize_images = normalize_images
        self.normalize_actions = normalize_actions
        self.normalize_proprio = normalize_proprio
        self.use_image_aug = use_image_aug
        self.use_stronger_image_aug = use_stronger_image_aug
        self.use_wrist_images = use_wrist_images
        self.use_third_person_images = use_third_person_images
        self.use_proprio = use_proprio
        self.use_memory_frame = use_memory_frame
        self.use_adapter_state = bool(use_adapter_state)
        self.adapter_state_dim = int(adapter_state_dim)
        self.use_adapter_state_tokens = bool(use_adapter_state_tokens)
        self.adapter_state_max_tokens = int(adapter_state_max_tokens)
        self.adapter_state_token_feature_dim = int(adapter_state_token_feature_dim)
        self.memory_frame_manifest_path = memory_frame_manifest_path
        self.memory_frame_variant = memory_frame_variant
        self.memory_frame_dim = int(memory_frame_dim)
        self.memory_frame_missing_policy = memory_frame_missing_policy
        self.memory_frame_filter_samples = bool(memory_frame_filter_samples)
        self.memory_manifest_sample_mode = bool(memory_manifest_sample_mode)
        self.memory_manifest_lazy_load = bool(memory_manifest_lazy_load)
        self.memory_manifest_value_mode = str(memory_manifest_value_mode or "mc_return")
        if self.memory_manifest_value_mode not in {"mc_return", "stage_progress"}:
            raise ValueError("memory_manifest_value_mode must be either 'mc_return' or 'stage_progress'")
        manifest_prob_total = (
            float(memory_manifest_policy_sample_prob)
            + float(memory_manifest_world_sample_prob)
            + float(memory_manifest_value_sample_prob)
        )
        if manifest_prob_total <= 0:
            memory_manifest_policy_sample_prob = 1.0
            memory_manifest_world_sample_prob = 0.0
            memory_manifest_value_sample_prob = 0.0
            manifest_prob_total = 1.0
        self.memory_manifest_policy_sample_prob = float(memory_manifest_policy_sample_prob) / manifest_prob_total
        self.memory_manifest_world_sample_prob = float(memory_manifest_world_sample_prob) / manifest_prob_total
        self.memory_manifest_value_sample_prob = float(memory_manifest_value_sample_prob) / manifest_prob_total
        self.lazy_episode_cache_size = max(0, int(lazy_episode_cache_size))
        self._lazy_episode_cache = OrderedDict()
        self.memory_text_field = str(memory_text_field or "")
        self.return_memory_frame_negative = bool(return_memory_frame_negative)
        self.memory_frame_negative_variant = memory_frame_negative_variant
        if (self.use_memory_frame or self.use_adapter_state or self.use_adapter_state_tokens) and not self.memory_frame_manifest_path:
            raise ValueError(
                "use_memory_frame=True, use_adapter_state=True, or use_adapter_state_tokens=True requires "
                "memory_frame_manifest_path. "
                "Set COSMOS_MEMORY_FRAME_MANIFEST or pass the path explicitly."
            )
        if self.memory_manifest_sample_mode and not self.memory_frame_manifest_path:
            raise ValueError("memory_manifest_sample_mode=True requires memory_frame_manifest_path.")
        if self.memory_manifest_lazy_load and not self.memory_manifest_sample_mode:
            raise ValueError("memory_manifest_lazy_load=True requires memory_manifest_sample_mode=True.")
        if self.memory_frame_missing_policy not in {"error", "zero"}:
            raise ValueError("memory_frame_missing_policy must be either 'error' or 'zero'")
        self.num_duplicates_per_image = num_duplicates_per_image
        self.rollout_data_dir = rollout_data_dir
        self.demonstration_sampling_prob = demonstration_sampling_prob
        self.success_rollout_sampling_prob = success_rollout_sampling_prob
        self.treat_success_rollouts_as_demos = treat_success_rollouts_as_demos
        self.return_value_function_returns = return_value_function_returns
        self.gamma = gamma

        assert self.use_wrist_images or self.use_third_person_images, (
            "Must use at least one of wrist images or third-person images!"
        )

        # Get all HDF5 files in data directory
        hdf5_files = get_hdf5_files(data_dir)

        # In debug mode, only load the first demo
        if os.environ.get("DEBUGGING", "False").lower() == "true":
            hdf5_files = hdf5_files[:1]

        # Placeholder list for rollout files (may be empty)
        rollout_hdf5_files = []
        if self.rollout_data_dir:
            assert os.path.exists(self.rollout_data_dir), (
                f"Error: Rollout data directory '{self.rollout_data_dir}' does not exist."
            )
            rollout_hdf5_files = get_hdf5_files(self.rollout_data_dir)

        # Load all episodes into RAM
        # Save dataset in this structure:
        # data = {
        #   episode index: {
        #      images=primary images,
        #      wrist_images=wrist images,
        #      proprio=proprio states,
        #      actions=actions,
        #      command=language instruction,
        #      num_steps=number of steps in episode,
        #      suite=task suite name,
        #      returns=observed returns,
        #   }
        # }
        self.data = {}
        self.rollout_episode_metadata = {}  # For lazy loading: episode_idx -> metadata dict
        self.num_episodes = 0
        self.num_steps = 0
        self.rollout_num_episodes = 0
        self.rollout_num_steps = 0
        self.unique_commands = set()
        manifest_dim = self.adapter_state_dim if self.use_adapter_state and not self.use_memory_frame else self.memory_frame_dim
        if self._uses_state_manifest():
            self._memory_frame_by_key = self._load_memory_frame_manifest(
                memory_frame_manifest_path,
                memory_frame_variant,
                manifest_dim,
            )
            self._memory_frame_negative_by_key = (
                self._load_memory_frame_manifest(
                    memory_frame_manifest_path,
                    memory_frame_negative_variant,
                    manifest_dim,
                )
                if self.return_memory_frame_negative
                else {}
            )
            self._memory_slot_success_label_by_key = self._load_memory_slot_success_manifest(
                memory_frame_manifest_path,
                memory_frame_variant,
            )
            self._memory_sample_weight_by_key = self._load_memory_sample_weight_manifest(
                memory_frame_manifest_path,
                memory_frame_variant,
            )
            self._memory_text_by_key = self._load_memory_text_manifest(
                memory_frame_manifest_path,
                memory_frame_variant,
                self.memory_text_field,
            )
            self._adapter_state_negative_action_by_key = self._load_adapter_state_negative_action_manifest(
                memory_frame_manifest_path,
                memory_frame_variant,
            )
            self._adapter_state_tokens_by_key = (
                self._load_adapter_state_tokens_manifest(memory_frame_manifest_path, memory_frame_variant)
                if self.use_adapter_state_tokens
                else {}
            )
            self._adapter_state_tokens_negative_by_key = (
                self._load_adapter_state_tokens_manifest(memory_frame_manifest_path, memory_frame_negative_variant)
                if self.use_adapter_state_tokens and self.return_memory_frame_negative
                else {}
            )
        else:
            self._memory_frame_by_key = {}
            self._memory_frame_negative_by_key = {}
            self._memory_slot_success_label_by_key = {}
            self._memory_sample_weight_by_key = {}
            self._memory_text_by_key = {}
            self._adapter_state_negative_action_by_key = {}
            self._adapter_state_tokens_by_key = {}
            self._adapter_state_tokens_negative_by_key = {}

        # Global step mapping from task suite name to list[global_step_idx]
        # Populated later in `_build_step_index_mapping()`
        self._suite_to_step_indices = {}
        if self.demonstration_sampling_prob > 0 and not self.memory_manifest_lazy_load:  # Only load demos if they are used
            for file in tqdm(hdf5_files):
                with h5py.File(file, "r") as f:
                    # Get demo keys and sort them numerically ("demo_0", "demo_1", ...)
                    demo_keys_list = list(f["data"].keys())
                    sorted_demo_keys = sorted(demo_keys_list, key=lambda x: int(x.split("_")[1]))

                    for demo_key in tqdm(sorted_demo_keys):
                        # Determine whether the dataset stores raw RGB frames or JPEG bytes
                        obs_group = f[f"data/{demo_key}/obs"]
                        # Agent-view (third-person) images
                        if "agentview_rgb" in obs_group:
                            images = obs_group["agentview_rgb"][:]  # (T, H, W, 3) uint8
                        elif "agentview_rgb_jpeg" in obs_group:
                            images = decode_jpeg_bytes_dataset(obs_group["agentview_rgb_jpeg"])
                        else:
                            raise KeyError("Neither 'agentview_rgb' nor 'agentview_rgb_jpeg' found in HDF5 file.")
                        # Wrist-mounted camera images
                        if "eye_in_hand_rgb" in obs_group:
                            wrist_images = obs_group["eye_in_hand_rgb"][:]
                        elif "eye_in_hand_rgb_jpeg" in obs_group:
                            wrist_images = decode_jpeg_bytes_dataset(obs_group["eye_in_hand_rgb_jpeg"])
                        else:
                            raise KeyError("Neither 'eye_in_hand_rgb' nor 'eye_in_hand_rgb_jpeg' found in HDF5 file.")
                        # Actions
                        actions = f[f"data/{demo_key}/actions"][:].astype(
                            np.float32
                        )  # (episode_len, action_dim=7), float32
                        # Proprio states
                        demo_group = f[f"data/{demo_key}"]
                        if "robot_states" in demo_group:
                            proprio = demo_group["robot_states"][:].astype(
                                np.float32
                            )  # (episode_len, proprio_dim=9), float32
                        elif "robot_states" in obs_group:
                            proprio = obs_group["robot_states"][:].astype(np.float32)
                        elif "ee_states" in obs_group and "gripper_states" in obs_group:
                            proprio = np.concatenate(
                                [
                                    obs_group["ee_states"][:].astype(np.float32),
                                    obs_group["gripper_states"][:].astype(np.float32),
                                ],
                                axis=-1,
                            )
                            if os.environ.get("COSMOS_ROBOMEM_PAD_PROPRIO_TO_9", "true").lower() == "true":
                                proprio = np.pad(proprio, ((0, 0), (0, max(0, 9 - proprio.shape[-1]))))[:, :9]
                        elif all(key in obs_group for key in ("ee_pos", "ee_ori", "gripper_states")):
                            proprio = np.concatenate(
                                [
                                    obs_group["ee_pos"][:].astype(np.float32),
                                    obs_group["ee_ori"][:].astype(np.float32),
                                    obs_group["gripper_states"][:].astype(np.float32),
                                ],
                                axis=-1,
                            )
                            if os.environ.get("COSMOS_ROBOMEM_PAD_PROPRIO_TO_9", "true").lower() == "true":
                                proprio = np.pad(proprio, ((0, 0), (0, max(0, 9 - proprio.shape[-1]))))[:, :9]
                        else:
                            raise KeyError(
                                "Could not find proprio states. Expected top-level robot_states, "
                                "obs/robot_states, or RoboMemArena obs/ee_states + obs/gripper_states."
                            )
                        # Compute language instruction
                        language_attr = demo_group.attrs.get("language_instruction")
                        if isinstance(language_attr, bytes):
                            command = language_attr.decode("utf-8")
                        elif language_attr is not None:
                            command = str(language_attr)
                        else:
                            raw_file_string = os.path.basename(file).split("/")[-1]
                            words = raw_file_string[:-10].split("_")
                            command = ""
                            for w in words:
                                if "SCENE" in w:
                                    command = ""
                                    continue
                                command = command + w + " "
                            command = command[:-1]
                        self.unique_commands.add(command)
                        num_steps = len(images)
                        # Add value function returns if applicable
                        if self.return_value_function_returns:
                            returns = compute_monte_carlo_returns(num_steps, terminal_reward=1.0, gamma=self.gamma)
                        # Add entry to dataset dict
                        self.data[self.num_episodes] = dict(
                            images=images,
                            wrist_images=wrist_images,
                            proprio=proprio,
                            actions=actions,
                            command=command,
                            num_steps=num_steps,
                            suite=os.path.relpath(file, self.data_dir).split(os.sep)[
                                0
                            ],  # Task suite folder name (e.g. libero_spatial_no_noops_rerendered)
                            returns=returns.copy() if self.return_value_function_returns else None,
                            hdf5_path=file,
                            demo_key=demo_key,
                        )
                        # Update number of episodes
                        self.num_episodes += 1
                        # Update number of steps
                        self.num_steps += num_steps

        # Build mapping from global step index to episode step
        self._build_step_index_mapping()

        self.chunk_size = chunk_size

        # If applicable, load precomputed T5 text embeddings
        if t5_text_embeddings_path != "":
            with open(t5_text_embeddings_path, "rb") as file:
                self.t5_text_embeddings = pickle.load(file)

        # Calculate dataset statistics if the stats file doesn't exist
        if self.memory_manifest_lazy_load:
            self.dataset_stats = self._load_or_compute_manifest_dataset_statistics()
        else:
            self.dataset_stats = load_or_compute_dataset_statistics(
                data_dir=self.data_dir,
                data=self.data,
                calculate_dataset_statistics_func=calculate_dataset_statistics,
            )

        # Normalize actions and/or proprio
        if self.normalize_actions or self.normalize_proprio:
            if self.normalize_actions:
                self.data = rescale_data(self.data, self.dataset_stats, "actions")
            if self.normalize_proprio:
                self.data = rescale_data(self.data, self.dataset_stats, "proprio")

            # Calculate post-normalization action statistics
            if self.memory_manifest_lazy_load:
                self.dataset_stats_post_norm = self._load_or_compute_manifest_post_norm_statistics()
            else:
                self.dataset_stats_post_norm = load_or_compute_post_normalization_statistics(
                    data_dir=self.data_dir,
                    data=self.data,
                    calculate_dataset_statistics_func=calculate_dataset_statistics,
                )

        # ====================================================================
        # If applicable, load rollout dataset metadata (lazy loading)
        # ====================================================================
        if len(rollout_hdf5_files) > 0:
            for file in tqdm(rollout_hdf5_files, desc="Loading rollout metadata"):
                with h5py.File(file, "r") as f:
                    # Determine storage format of images (raw vs. JPEG)
                    if "primary_images" in f:
                        is_jpeg = False
                        num_steps = len(f["primary_images"])
                    elif "primary_images_jpeg" in f:
                        is_jpeg = True
                        num_steps = len(f["primary_images_jpeg"])
                    else:
                        raise KeyError(f"No primary/wrist images found in rollout file: {file}")

                    # Get task description
                    command = f.attrs.get("task_description", "")
                    self.unique_commands.add(command)
                    # Get success flag
                    success = bool(f.attrs.get("success", False))

                    # Store metadata for lazy loading
                    self.rollout_episode_metadata[self.rollout_num_episodes] = dict(
                        file_path=file,
                        command=command,
                        num_steps=num_steps,
                        success=success,
                        is_jpeg=is_jpeg,  # Flag to indicate JPEG compression
                    )
                    # Add value function returns if applicable
                    if self.return_value_function_returns:
                        # Get success label
                        success = bool(f.attrs.get("success"))
                        terminal_reward = 1.0 if success else 0.0
                        returns = compute_monte_carlo_returns(
                            num_steps, terminal_reward=terminal_reward, gamma=self.gamma
                        )
                        self.rollout_episode_metadata[self.rollout_num_episodes]["returns"] = returns.copy()

                    self.rollout_num_episodes += 1
                    self.rollout_num_steps += num_steps

            # If applicable, copy successful rollout episodes into demonstration dataset
            if self.treat_success_rollouts_as_demos:
                for ep_idx, ep_meta in self.rollout_episode_metadata.items():
                    if not ep_meta.get("success", False):
                        continue

                    # Lazy load rollout episode data
                    episode_data = self._load_rollout_episode_data(ep_meta)

                    # Decode to raw uint8 arrays for demos if source was JPEG bytes
                    if episode_data.get("is_jpeg", False):
                        images = np.stack([decode_single_jpeg_frame(b) for b in episode_data["images"]], axis=0).astype(
                            np.uint8
                        )
                        wrist_images = np.stack(
                            [decode_single_jpeg_frame(b) for b in episode_data["wrist_images"]], axis=0
                        ).astype(np.uint8)
                    else:
                        images = episode_data["images"]
                        wrist_images = episode_data["wrist_images"]

                    actions = episode_data["actions"]
                    proprio = episode_data["proprio"]

                    # Determine suite name from rollout directory (for balanced sampling bookkeeping)
                    if "suite=libero_spatial" in ep_meta["file_path"]:
                        suite_name = "libero_spatial"
                    elif "suite=libero_object" in ep_meta["file_path"]:
                        suite_name = "libero_object"
                    elif "suite=libero_goal" in ep_meta["file_path"]:
                        suite_name = "libero_goal"
                    elif "suite=libero_10" in ep_meta["file_path"]:
                        suite_name = "libero_10"
                    else:
                        raise ValueError(
                            f"Could not determine suite name from rollout file path: {ep_meta['file_path']}"
                        )

                    # Use precomputed returns
                    returns = ep_meta.get("returns")
                    if returns is not None:
                        returns = returns.copy()

                    # Insert into demonstration dataset
                    self.data[self.num_episodes] = dict(
                        images=images,
                        wrist_images=wrist_images,
                        proprio=proprio,
                        actions=actions,
                        command=ep_meta.get("command"),
                        num_steps=ep_meta.get("num_steps"),
                        suite=suite_name,
                        returns=returns,
                        hdf5_path=ep_meta.get("file_path"),
                        demo_key=ep_meta.get("demo_key", ""),
                    )
                    self.unique_commands.add(ep_meta.get("command"))
                    self.num_episodes += 1
                    self.num_steps += ep_meta.get("num_steps")

                # Rebuild step index mapping to include newly added demos
                self._build_step_index_mapping()

            # Build mapping from global rollout step → (episode, rel_idx)
            self._build_rollout_step_index_mapping()

        # Calculate epoch structure and counts
        self._calculate_epoch_structure()
        if self.memory_manifest_sample_mode:
            if self.memory_manifest_lazy_load:
                self._manifest_sample_records = self._build_lazy_manifest_sample_records(
                    self.memory_frame_manifest_path,
                    self.memory_frame_variant,
                )
            else:
                self._manifest_sample_records = self._build_manifest_sample_records(
                    self.memory_frame_manifest_path,
                    self.memory_frame_variant,
                )
            if not self._manifest_sample_records:
                raise RuntimeError(
                    "memory_manifest_sample_mode=True but no matching manifest samples were found: "
                    f"path={self.memory_frame_manifest_path}, variant={self.memory_frame_variant}"
                )
            self.adjusted_demo_count = len(self._manifest_sample_records)
            self.adjusted_success_rollout_count = 0
            self.adjusted_failure_rollout_count = 0
            self.epoch_length = len(self._manifest_sample_records)
        else:
            self._manifest_sample_records = []

    def _calculate_epoch_structure(self):
        """Calculate epoch layout with proper scaling: demos, success rollouts, failure rollouts."""
        # Initialize rollout step counts if not available
        if not hasattr(self, "_rollout_success_total_steps"):
            self._rollout_success_total_steps = 0
        if not hasattr(self, "_rollout_failure_total_steps"):
            self._rollout_failure_total_steps = 0
        if not hasattr(self, "_rollout_total_steps"):
            self._rollout_total_steps = self._rollout_success_total_steps + self._rollout_failure_total_steps

        demo_base_count = self.num_steps

        result = calculate_epoch_structure(
            num_steps=demo_base_count,
            rollout_success_total_steps=self._rollout_success_total_steps,
            rollout_failure_total_steps=self._rollout_failure_total_steps,
            demonstration_sampling_prob=self.demonstration_sampling_prob,
            success_rollout_sampling_prob=self.success_rollout_sampling_prob,
        )
        self.adjusted_demo_count = result["adjusted_demo_count"]
        self.adjusted_success_rollout_count = result["adjusted_success_rollout_count"]
        self.adjusted_failure_rollout_count = result["adjusted_failure_rollout_count"]
        self.epoch_length = result["epoch_length"]

    def _build_step_index_mapping(self):
        """Build a mapping from global step index to (episode index, relative index within episode)."""
        self._step_to_episode_map = {}
        self._total_steps = 0

        # Reset suite mapping if it already exists
        self._suite_to_step_indices = defaultdict(list)

        for episode_idx, episode_data in self.data.items():
            num_steps = episode_data["num_steps"]
            for i in range(num_steps):
                if self._uses_state_manifest() and self.memory_frame_filter_samples and not self._has_memory_frame(
                    episode_data, i
                ):
                    continue
                self._step_to_episode_map[self._total_steps] = (episode_idx, i)
                self._suite_to_step_indices[episode_data["suite"]].append(self._total_steps)
                self._total_steps += 1

        if self._uses_state_manifest() and self.memory_frame_filter_samples:
            self.num_steps = self._total_steps

        # Additional bookkeeping for balanced sampling
        self._suites = list(self._suite_to_step_indices.keys())
        if len(self._suites) > 0:
            self._max_suite_len = max(len(v) for v in self._suite_to_step_indices.values())

    def _build_rollout_step_index_mapping(self):
        """Build mapping for rollout dataset with separate tracking for successful/failure episodes."""
        result = build_rollout_step_index_mapping({}, self.rollout_episode_metadata)
        self._rollout_success_step_to_episode_map = result["_rollout_success_step_to_episode_map"]
        self._rollout_failure_step_to_episode_map = result["_rollout_failure_step_to_episode_map"]
        self._rollout_success_total_steps = result["_rollout_success_total_steps"]
        self._rollout_failure_total_steps = result["_rollout_failure_total_steps"]
        self._rollout_total_steps = result["_rollout_total_steps"]

    def _load_rollout_episode_data(self, episode_metadata):
        """
        Load rollout episode data from HDF5 file using metadata.

        Args:
            episode_metadata (dict): Episode metadata containing file_path, success, etc.

        Returns:
            dict: Episode data dictionary with loaded arrays
        """
        file_path = episode_metadata["file_path"]

        with h5py.File(file_path, "r") as f:
            # Load images based on storage format
            if episode_metadata["is_jpeg"]:
                # Store raw JPEG bytes
                images = f["primary_images_jpeg"][:]
                wrist_images = f["wrist_images_jpeg"][:]
            else:
                images = f["primary_images"][:]
                wrist_images = f["wrist_images"][:]

            # Load actions and proprio
            actions = f["actions"][:].astype(np.float32)
            proprio = f["proprio"][:].astype(np.float32)

            # Apply normalization if needed
            if self.normalize_actions:
                actions = rescale_episode_data({"actions": actions}, self.dataset_stats, "actions")
            if self.normalize_proprio:
                proprio = rescale_episode_data(
                    {"proprio": proprio},
                    self.dataset_stats,
                    "proprio",
                )

            # Create episode data dictionary
            episode_data = dict(
                images=images,
                wrist_images=wrist_images,
                proprio=proprio,
                actions=actions,
                command=episode_metadata["command"],
                num_steps=episode_metadata["num_steps"],
                success=episode_metadata["success"],
                is_jpeg=episode_metadata["is_jpeg"],
                hdf5_path=episode_metadata["file_path"],
                demo_key=episode_metadata.get("demo_key", ""),
            )

            return episode_data

    @staticmethod
    def _read_proprio_from_demo(demo_group, obs_group) -> np.ndarray:
        if "robot_states" in demo_group:
            return demo_group["robot_states"][:].astype(np.float32)
        if "robot_states" in obs_group:
            return obs_group["robot_states"][:].astype(np.float32)
        if "ee_states" in obs_group and "gripper_states" in obs_group:
            proprio = np.concatenate(
                [
                    obs_group["ee_states"][:].astype(np.float32),
                    obs_group["gripper_states"][:].astype(np.float32),
                ],
                axis=-1,
            )
            if os.environ.get("COSMOS_ROBOMEM_PAD_PROPRIO_TO_9", "true").lower() == "true":
                proprio = np.pad(proprio, ((0, 0), (0, max(0, 9 - proprio.shape[-1]))))[:, :9]
            return proprio
        if all(key in obs_group for key in ("ee_pos", "ee_ori", "gripper_states")):
            proprio = np.concatenate(
                [
                    obs_group["ee_pos"][:].astype(np.float32),
                    obs_group["ee_ori"][:].astype(np.float32),
                    obs_group["gripper_states"][:].astype(np.float32),
                ],
                axis=-1,
            )
            if os.environ.get("COSMOS_ROBOMEM_PAD_PROPRIO_TO_9", "true").lower() == "true":
                proprio = np.pad(proprio, ((0, 0), (0, max(0, 9 - proprio.shape[-1]))))[:, :9]
            return proprio
        raise KeyError(
            "Could not find proprio states. Expected top-level robot_states, "
            "obs/robot_states, or RoboMemArena obs/ee_states + obs/gripper_states."
        )

    @staticmethod
    def _read_command_from_demo(file_path: str, demo_group) -> str:
        language_attr = demo_group.attrs.get("language_instruction")
        if isinstance(language_attr, bytes):
            return language_attr.decode("utf-8")
        if language_attr is not None:
            return str(language_attr)
        raw_file_string = os.path.basename(file_path).split("/")[-1]
        words = raw_file_string[:-10].split("_")
        command = ""
        for word in words:
            if "SCENE" in word:
                command = ""
                continue
            command = command + word + " "
        return command[:-1]

    def _read_demo_actions_proprio(self, hdf5_path: str, demo_key: str) -> tuple[np.ndarray, np.ndarray]:
        with h5py.File(hdf5_path, "r") as f:
            obs_group = f[f"data/{demo_key}/obs"]
            demo_group = f[f"data/{demo_key}"]
            actions = f[f"data/{demo_key}/actions"][:].astype(np.float32)
            proprio = self._read_proprio_from_demo(demo_group, obs_group)
        return actions, proprio

    def _read_manifest_row_actions_proprio(self, row: dict) -> tuple[np.ndarray, np.ndarray]:
        sequence = row.get("hdf5_sequence")
        if not isinstance(sequence, list) or not sequence:
            return self._read_demo_actions_proprio(
                os.path.normpath(str(row.get("hdf5_path", ""))),
                str(row.get("demo_key", "")),
            )
        actions = []
        proprio = []
        for item in sequence:
            if not isinstance(item, dict):
                continue
            sub_actions, sub_proprio = self._read_demo_actions_proprio(
                os.path.normpath(str(item.get("hdf5_path", ""))),
                str(item.get("demo_key", row.get("demo_key", "demo_0"))),
            )
            actions.append(sub_actions)
            proprio.append(sub_proprio)
        if not actions or not proprio:
            raise RuntimeError(f"Manifest sequence row has no readable HDF5 segments: {row.get('episode_uid')}")
        return np.concatenate(actions, axis=0), np.concatenate(proprio, axis=0)

    def _load_demo_episode_data(self, hdf5_path: str, demo_key: str, *, normalize: bool) -> dict:
        with h5py.File(hdf5_path, "r") as f:
            obs_group = f[f"data/{demo_key}/obs"]
            if "agentview_rgb" in obs_group:
                images = obs_group["agentview_rgb"][:]
            elif "agentview_rgb_jpeg" in obs_group:
                images = decode_jpeg_bytes_dataset(obs_group["agentview_rgb_jpeg"])
            else:
                raise KeyError("Neither 'agentview_rgb' nor 'agentview_rgb_jpeg' found in HDF5 file.")
            if "eye_in_hand_rgb" in obs_group:
                wrist_images = obs_group["eye_in_hand_rgb"][:]
            elif "eye_in_hand_rgb_jpeg" in obs_group:
                wrist_images = decode_jpeg_bytes_dataset(obs_group["eye_in_hand_rgb_jpeg"])
            else:
                raise KeyError("Neither 'eye_in_hand_rgb' nor 'eye_in_hand_rgb_jpeg' found in HDF5 file.")
            actions = f[f"data/{demo_key}/actions"][:].astype(np.float32)
            demo_group = f[f"data/{demo_key}"]
            proprio = self._read_proprio_from_demo(demo_group, obs_group)
            command = self._read_command_from_demo(hdf5_path, demo_group)

        if normalize:
            if self.normalize_actions:
                actions = rescale_episode_data({"actions": actions}, self.dataset_stats, "actions")
            if self.normalize_proprio:
                proprio = rescale_episode_data({"proprio": proprio}, self.dataset_stats, "proprio")

        num_steps = len(images)
        returns = compute_monte_carlo_returns(num_steps, terminal_reward=1.0, gamma=self.gamma)
        return dict(
            images=images,
            wrist_images=wrist_images,
            proprio=proprio,
            actions=actions,
            command=command,
            num_steps=num_steps,
            suite=os.path.relpath(hdf5_path, self.data_dir).split(os.sep)[0],
            returns=returns.copy() if self.return_value_function_returns else None,
            hdf5_path=hdf5_path,
            demo_key=demo_key,
        )

    def _stage_progress_returns_from_manifest_sequence(self, row: dict, num_steps: int) -> np.ndarray:
        """Dense [-1, 1] progress labels for manifest-backed skill/episode sequences.

        RoboMemArena rows can represent either a full reconstructed episode or a
        single local subtask.  For full episodes, progress advances by sequence
        index plus local progress inside each subtask.  For local subtasks this
        reduces to a smooth local skill-progress label.  We use sequence_index
        rather than raw subtask order because RoboMemArena contains duplicate or
        gapped order annotations in some tasks.
        """

        sequence = row.get("hdf5_sequence")
        if not isinstance(sequence, list) or not sequence or num_steps <= 0:
            return compute_monte_carlo_returns(num_steps, terminal_reward=1.0, gamma=self.gamma)

        returns = np.full((num_steps,), -1.0, dtype=np.float32)
        valid_items = [item for item in sequence if isinstance(item, dict)]
        num_segments = max(1, len(valid_items))
        for fallback_idx, item in enumerate(valid_items):
            start = int(item.get("start", 0))
            length = int(item.get("length", max(1, int(item.get("end", start + 1)) - start)))
            end = int(item.get("end", start + length))
            start = max(0, min(num_steps, start))
            end = max(start + 1, min(num_steps, end))
            segment_idx = int(item.get("sequence_index", fallback_idx))
            segment_idx = max(0, min(num_segments - 1, segment_idx))
            denom = max(1, end - start - 1)
            local_idx = np.arange(start, end, dtype=np.float32) - float(start)
            progress = (float(segment_idx) + local_idx / float(denom)) / float(num_segments)
            returns[start:end] = np.clip(2.0 * progress - 1.0, -1.0, 1.0).astype(np.float32)

        # Fill any gaps caused by malformed sequence boundaries with nearest
        # committed progress rather than leaving artificial terminal rewards.
        last_value = -1.0
        for idx in range(num_steps):
            if returns[idx] <= -1.0 and idx > 0:
                returns[idx] = last_value
            last_value = returns[idx]
        return returns

    def _returns_for_manifest_row(self, row: dict, num_steps: int) -> np.ndarray:
        if self.memory_manifest_value_mode == "stage_progress":
            return self._stage_progress_returns_from_manifest_sequence(row, num_steps)
        return compute_monte_carlo_returns(num_steps, terminal_reward=1.0, gamma=self.gamma)

    def _load_demo_sequence_episode_data(self, row: dict, *, normalize: bool) -> dict:
        sequence = row.get("hdf5_sequence")
        if not isinstance(sequence, list) or not sequence:
            raise ValueError("Expected non-empty hdf5_sequence in manifest row.")

        actions = []
        proprio = []
        paths = []
        demo_keys = []
        for item in sequence:
            if not isinstance(item, dict):
                continue
            hdf5_path = os.path.normpath(str(item.get("hdf5_path", "")))
            demo_key = str(item.get("demo_key", row.get("demo_key", "demo_0")))
            sub_actions, sub_proprio = self._read_demo_actions_proprio(hdf5_path, demo_key)
            actions.append(sub_actions)
            proprio.append(sub_proprio)
            paths.append(hdf5_path)
            demo_keys.append(demo_key)

        if not actions:
            raise RuntimeError(f"Manifest sequence row has no readable HDF5 segments: {row.get('episode_uid')}")

        images_array = LazyHDF5SequenceImageArray(sequence, "agentview", str(row.get("demo_key", "demo_0")))
        wrist_images_array = LazyHDF5SequenceImageArray(sequence, "wrist", str(row.get("demo_key", "demo_0")))
        actions_array = np.concatenate(actions, axis=0).astype(np.float32)
        proprio_array = np.concatenate(proprio, axis=0).astype(np.float32)

        if normalize:
            if self.normalize_actions:
                actions_array = rescale_episode_data({"actions": actions_array}, self.dataset_stats, "actions")
            if self.normalize_proprio:
                proprio_array = rescale_episode_data({"proprio": proprio_array}, self.dataset_stats, "proprio")

        num_steps = len(images_array)
        command = str(row.get("instruction") or row.get("full_task_prompt") or row.get("local_goal_text") or "")
        if not command:
            command = os.path.basename(paths[0]).replace("_", " ").replace(".hdf5", "") if paths else ""
        returns = self._returns_for_manifest_row(row, num_steps)
        return dict(
            images=images_array,
            wrist_images=wrist_images_array,
            proprio=proprio_array,
            actions=actions_array,
            command=command,
            num_steps=num_steps,
            suite=os.path.relpath(paths[0], self.data_dir).split(os.sep)[0] if paths else "",
            returns=returns.copy() if self.return_value_function_returns else None,
            hdf5_path=os.path.normpath(str(row.get("hdf5_path", paths[0]))),
            demo_key=str(row.get("demo_key", demo_keys[0] if demo_keys else "demo_0")),
            hdf5_sequence=paths,
            episode_uid=str(row.get("episode_uid", "")),
        )

    def _load_lazy_manifest_episode(self, row: dict) -> dict:
        sequence = row.get("hdf5_sequence")
        if isinstance(sequence, list) and sequence:
            cache_key = (
                "sequence",
                str(row.get("episode_uid", "")),
                tuple(
                    (
                        os.path.normpath(str(item.get("hdf5_path", ""))),
                        str(item.get("demo_key", row.get("demo_key", "demo_0"))),
                    )
                    for item in sequence
                    if isinstance(item, dict)
                ),
            )
        else:
            hdf5_path = os.path.normpath(str(row.get("hdf5_path", "")))
            demo_key = str(row.get("demo_key", ""))
            cache_key = (hdf5_path, demo_key)
        cached = self._lazy_episode_cache.get(cache_key)
        if cached is not None:
            self._lazy_episode_cache.move_to_end(cache_key)
            return cached
        if isinstance(sequence, list) and sequence:
            episode = self._load_demo_sequence_episode_data(row, normalize=True)
        else:
            episode = self._load_demo_episode_data(hdf5_path, demo_key, normalize=True)
        if self.lazy_episode_cache_size > 0:
            self._lazy_episode_cache[cache_key] = episode
            self._lazy_episode_cache.move_to_end(cache_key)
            while len(self._lazy_episode_cache) > self.lazy_episode_cache_size:
                self._lazy_episode_cache.popitem(last=False)
        return episode

    @staticmethod
    def _json_stats_to_arrays(json_stats: dict) -> dict:
        return {stat_name: np.asarray(stat_value) for stat_name, stat_value in json_stats.items()}

    @staticmethod
    def _write_json_stats(path: str, stats: dict) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json_stats = {stat_name: np.asarray(stat_value).tolist() for stat_name, stat_value in stats.items()}
        tmp_path = f"{path}.{os.getpid()}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(json_stats, f, indent=4)
        os.replace(tmp_path, path)

    def _manifest_episode_rows(self, variant: str | None = None) -> list[dict]:
        records = []
        seen = set()
        with open(self.memory_frame_manifest_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if variant is not None and row.get("memory_variant") != variant:
                    continue
                sequence = row.get("hdf5_sequence")
                if isinstance(sequence, list) and sequence:
                    key = (
                        "sequence",
                        str(row.get("episode_uid", "")),
                        tuple(
                            (
                                os.path.normpath(str(item.get("hdf5_path", ""))),
                                str(item.get("demo_key", row.get("demo_key", "demo_0"))),
                            )
                            for item in sequence
                            if isinstance(item, dict)
                        ),
                    )
                else:
                    hdf5_path = os.path.normpath(str(row.get("hdf5_path", "")))
                    demo_key = str(row.get("demo_key", ""))
                    key = ("single", hdf5_path, demo_key)
                if key in seen:
                    continue
                seen.add(key)
                records.append(row)
        return records

    def _compute_manifest_dataset_statistics(self, *, post_norm: bool = False) -> dict:
        all_actions = []
        all_proprio = []
        for row in tqdm(
            self._manifest_episode_rows(self.memory_frame_variant),
            desc="Computing lazy manifest statistics",
        ):
            actions, proprio = self._read_manifest_row_actions_proprio(row)
            if post_norm:
                actions = rescale_episode_data({"actions": actions}, self.dataset_stats, "actions")
                proprio = rescale_episode_data({"proprio": proprio}, self.dataset_stats, "proprio")
            all_actions.append(actions)
            all_proprio.append(proprio)
        if not all_actions or not all_proprio:
            raise RuntimeError(
                "Cannot compute lazy manifest dataset statistics: no manifest episodes were found. "
                f"path={self.memory_frame_manifest_path}, variant={self.memory_frame_variant}"
            )
        all_actions_array = np.concatenate(all_actions, axis=0)
        all_proprio_array = np.concatenate(all_proprio, axis=0)
        return {
            "actions_min": np.min(all_actions_array, axis=0),
            "actions_max": np.max(all_actions_array, axis=0),
            "actions_mean": np.mean(all_actions_array, axis=0),
            "actions_std": np.std(all_actions_array, axis=0),
            "actions_median": np.median(all_actions_array, axis=0),
            "proprio_min": np.min(all_proprio_array, axis=0),
            "proprio_max": np.max(all_proprio_array, axis=0),
            "proprio_mean": np.mean(all_proprio_array, axis=0),
            "proprio_std": np.std(all_proprio_array, axis=0),
            "proprio_median": np.median(all_proprio_array, axis=0),
        }

    def _load_or_compute_manifest_dataset_statistics(self) -> dict:
        dataset_stats_path = os.path.join(self.data_dir, "dataset_statistics.json")
        if os.path.exists(dataset_stats_path):
            with open(dataset_stats_path, "r") as f:
                json_stats = json.load(f)
            print(f"Loaded dataset statistics from: {dataset_stats_path}")
            return self._json_stats_to_arrays(json_stats)
        stats = self._compute_manifest_dataset_statistics(post_norm=False)
        self._write_json_stats(dataset_stats_path, stats)
        print(f"Dataset statistics saved to: {dataset_stats_path}")
        return stats

    def _load_or_compute_manifest_post_norm_statistics(self) -> dict:
        dataset_stats_post_norm_path = os.path.join(self.data_dir, "dataset_statistics_post_norm.json")
        if os.path.exists(dataset_stats_post_norm_path):
            with open(dataset_stats_post_norm_path, "r") as f:
                json_stats = json.load(f)
            print(f"Loaded post-normalization dataset statistics from: {dataset_stats_post_norm_path}")
            return self._json_stats_to_arrays(json_stats)
        stats = self._compute_manifest_dataset_statistics(post_norm=True)
        self._write_json_stats(dataset_stats_post_norm_path, stats)
        print(f"Post-normalization dataset statistics saved to: {dataset_stats_post_norm_path}")
        return stats

    def _build_lazy_manifest_sample_records(self, path: str, variant: str) -> list[dict]:
        records = []
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("memory_variant") != variant:
                    continue
                record = dict(row)
                record["_episode_idx"] = -1
                record["_relative_step_idx"] = int(row.get("frame_start", 0))
                record["_manifest_line_number"] = int(line_number)
                records.append(record)
        return records

    def _build_manifest_sample_records(self, path: str, variant: str) -> list[dict]:
        episode_by_key = {}
        for episode_idx, episode_data in self.data.items():
            hdf5_path = episode_data.get("hdf5_path", "")
            demo_key = episode_data.get("demo_key", "")
            for frame_start in range(int(episode_data.get("num_steps", 0))):
                for key in self._memory_lookup_keys(hdf5_path, demo_key, frame_start):
                    episode_by_key[key] = (episode_idx, frame_start)

        records = []
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("memory_variant") != variant:
                    continue
                hdf5_path = row.get("hdf5_path", "")
                demo_key = row.get("demo_key", "")
                frame_start = int(row.get("frame_start", 0))
                resolved = None
                for key in self._memory_lookup_keys(hdf5_path, demo_key, frame_start):
                    resolved = episode_by_key.get(key)
                    if resolved is not None:
                        break
                if resolved is None:
                    if self.memory_frame_missing_policy == "error":
                        raise KeyError(
                            "Manifest sample does not resolve to a loaded LIBERO episode: "
                            f"line={line_number}, hdf5_path={hdf5_path}, demo_key={demo_key}, "
                            f"frame_start={frame_start}"
                        )
                    continue
                episode_idx, relative_step_idx = resolved
                record = dict(row)
                record["_episode_idx"] = int(episode_idx)
                record["_relative_step_idx"] = int(relative_step_idx)
                record["_manifest_line_number"] = int(line_number)
                records.append(record)
        return records

    def _target_action_from_manifest_row(
        self,
        row: dict | None,
        reference_action_chunk: np.ndarray,
    ) -> np.ndarray:
        if not row:
            return reference_action_chunk
        action = None
        for field in (
            "policy_target_action",
            "target_action",
            "candidate_action",
            "grpo_action",
            "sampled_action",
        ):
            if field in row:
                action = row[field]
                break
        if action is None:
            return reference_action_chunk
        action = np.asarray(action, dtype=np.float32)
        if action.ndim == 1:
            if action.shape[0] % reference_action_chunk.shape[1] != 0:
                raise ValueError(f"Cannot reshape manifest target action with shape {action.shape}")
            action = action.reshape(-1, reference_action_chunk.shape[1])
        if action.ndim != 2:
            raise ValueError(f"Expected 2D manifest target action, got shape {action.shape}")
        action_space = str(
            row.get("policy_target_action_space")
            or row.get("target_action_space")
            or row.get("candidate_action_space")
            or "raw_hdf5"
        )
        if self.normalize_actions and action_space in {"raw", "raw_hdf5", "env_unnormalized"}:
            action = rescale_episode_data({"actions": action.copy()}, self.dataset_stats, "actions")
        if action.shape[0] < reference_action_chunk.shape[0]:
            pad = np.repeat(action[-1:, :], reference_action_chunk.shape[0] - action.shape[0], axis=0)
            action = np.concatenate([action, pad], axis=0)
        action = action[: reference_action_chunk.shape[0]]
        if action.shape[1] != reference_action_chunk.shape[1]:
            raise ValueError(
                f"Manifest target action dim mismatch: got {action.shape[1]}, "
                f"expected {reference_action_chunk.shape[1]}"
            )
        return action.astype(np.float32, copy=True)

    @staticmethod
    def _sample_weight_from_manifest_row(row: dict | None) -> np.ndarray | None:
        if not row:
            return None
        for field in ("sample_weight", "rl_weight", "advantage_weight", "grpo_weight"):
            if field in row:
                return np.asarray(max(0.0, float(row[field])), dtype=np.float32)
        return None

    @staticmethod
    def _grpo_fields_from_manifest_row(row: dict | None) -> dict[str, np.ndarray]:
        if not row:
            return {
                "grpo_advantage": np.asarray(0.0, dtype=np.float32),
                "grpo_old_logprob": np.asarray(0.0, dtype=np.float32),
                "grpo_reward": np.asarray(0.0, dtype=np.float32),
                "grpo_valid": np.asarray(0.0, dtype=np.float32),
            }

        reward = row.get("grpo_reward", row.get("value_reward", row.get("reward", 0.0)))
        advantage = row.get("grpo_advantage", row.get("advantage", 0.0))
        old_logprob = row.get(
            "grpo_old_logprob",
            row.get("old_logprob", row.get("behavior_logprob", row.get("old_logprob_proxy", 0.0))),
        )
        valid = row.get("grpo_valid", 1.0 if "grpo_advantage" in row else 0.0)
        return {
            "grpo_advantage": np.asarray(float(advantage), dtype=np.float32),
            "grpo_old_logprob": np.asarray(float(old_logprob), dtype=np.float32),
            "grpo_reward": np.asarray(float(reward), dtype=np.float32),
            "grpo_valid": np.asarray(float(valid), dtype=np.float32),
        }

    @staticmethod
    def _memory_lookup_keys(hdf5_path: str, demo_key: str, frame_start: int):
        norm_path = os.path.normpath(str(hdf5_path))
        yield (norm_path, str(demo_key), int(frame_start))
        yield (os.path.basename(norm_path), str(demo_key), int(frame_start))

    def _has_memory_frame(self, episode_data: dict, relative_step_idx: int) -> bool:
        if not self._uses_state_manifest():
            return False
        hdf5_path = episode_data.get("hdf5_path", "")
        demo_key = episode_data.get("demo_key", "")
        if self.use_adapter_state_tokens and self._adapter_state_tokens_by_key:
            return any(
                key in self._adapter_state_tokens_by_key
                for key in self._memory_lookup_keys(hdf5_path, demo_key, relative_step_idx)
            )
        return any(
            key in self._memory_frame_by_key for key in self._memory_lookup_keys(hdf5_path, demo_key, relative_step_idx)
        )

    def _load_memory_frame_manifest(self, path: str, variant: str, dim: int) -> dict:
        if not path:
            return {}
        if not os.path.exists(path):
            raise FileNotFoundError(f"memory_frame_manifest_path does not exist: {path}")
        mapping = {}
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("memory_variant") != variant:
                    continue
                frame = np.asarray(row["memory_frame"], dtype=np.float32).reshape(-1)
                if frame.shape[0] != dim:
                    raise ValueError(f"Expected {dim}D memory frame, got {frame.shape[0]} in {path}")
                for key in self._memory_lookup_keys(row.get("hdf5_path", ""), row.get("demo_key", ""), row["frame_start"]):
                    mapping[key] = frame
        return mapping

    def _load_memory_slot_success_manifest(self, path: str, variant: str) -> dict:
        if not path:
            return {}
        if not os.path.exists(path):
            raise FileNotFoundError(f"memory_frame_manifest_path does not exist: {path}")
        mapping = {}
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("memory_variant") != variant:
                    continue
                label = np.asarray(slot_success_label_from_manifest_row(row), dtype=np.float32)
                for key in self._memory_lookup_keys(row.get("hdf5_path", ""), row.get("demo_key", ""), row["frame_start"]):
                    mapping[key] = label
        return mapping

    def _load_memory_sample_weight_manifest(self, path: str, variant: str) -> dict:
        if not path:
            return {}
        if not os.path.exists(path):
            raise FileNotFoundError(f"memory_frame_manifest_path does not exist: {path}")
        mapping = {}
        weight_fields = ("sample_weight", "rl_weight", "advantage_weight")
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("memory_variant") != variant:
                    continue
                weight = 1.0
                for field in weight_fields:
                    if field in row:
                        weight = float(row[field])
                        break
                weight = np.asarray(max(0.0, weight), dtype=np.float32)
                for key in self._memory_lookup_keys(row.get("hdf5_path", ""), row.get("demo_key", ""), row["frame_start"]):
                    mapping[key] = weight
        return mapping

    def _load_memory_text_manifest(self, path: str, variant: str, field: str) -> dict:
        if not path or not field:
            return {}
        if not os.path.exists(path):
            raise FileNotFoundError(f"memory_frame_manifest_path does not exist: {path}")
        mapping = {}
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("memory_variant") != variant:
                    continue
                text = self._manifest_text_from_row(row, field)
                if not isinstance(text, str) or not text.strip():
                    continue
                for key in self._memory_lookup_keys(row.get("hdf5_path", ""), row.get("demo_key", ""), row["frame_start"]):
                    mapping[key] = text.strip()
        return mapping

    @staticmethod
    def _manifest_text_from_row(row: dict, field: str) -> str | None:
        metadata = row.get("memory_metadata", {})
        if isinstance(metadata, dict):
            # Use the per-variant memory payload first. Top-level local_goal_text
            # is tied to the current sample and does not change for stale/shuffled
            # variants generated from other states.
            if field in {"local_goal_text", "active_phase_text", "current_subgoal"}:
                for key in ("active_phase_text", "local_goal_text", "current_subgoal"):
                    value = metadata.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
            if field in {"expected_postcondition", "active_slot"}:
                for key in ("active_slot", "expected_postcondition"):
                    value = metadata.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
            value = metadata.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    @staticmethod
    def _normalize_text_key(value: str | None) -> str:
        return " ".join(str(value or "").replace("_", " ").strip().split())

    def _lookup_t5_text_embedding(self, text_key: str, manifest_record: dict | None = None):
        candidates = []
        for value in (text_key, self._normalize_text_key(text_key)):
            if value and value not in candidates:
                candidates.append(value)
        if manifest_record:
            for field in ("local_goal_text", "active_phase_text", "instruction"):
                if field == "instruction":
                    value = manifest_record.get(field)
                else:
                    value = self._manifest_text_from_row(manifest_record, field)
                for candidate in (value, self._normalize_text_key(value)):
                    if candidate and candidate not in candidates:
                        candidates.append(candidate)
        for candidate in candidates:
            if candidate in self.t5_text_embeddings:
                return self.t5_text_embeddings[candidate]
        preview = sorted(str(key) for key in self.t5_text_embeddings.keys())[:10]
        raise KeyError(
            "Missing T5 text embedding for text_key="
            f"{text_key!r}; tried={candidates!r}; cache_preview={preview!r}. "
            "Regenerate the T5 cache or normalize manifest/demo text."
        )

    def _load_adapter_state_negative_action_manifest(self, path: str, variant: str) -> dict:
        if not path:
            return {}
        if not os.path.exists(path):
            raise FileNotFoundError(f"memory_frame_manifest_path does not exist: {path}")
        mapping = {}
        action_fields = (
            "adapter_state_negative_action",
            "negative_target_action",
            "_negative_target_action",
        )
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("memory_variant") != variant:
                    continue
                action = None
                for field in action_fields:
                    if field in row:
                        action = row[field]
                        break
                if action is None:
                    continue
                action = np.asarray(action, dtype=np.float32)
                if action.ndim == 1:
                    if action.shape[0] % 7 != 0:
                        raise ValueError(f"Cannot reshape 1D negative action with shape {action.shape} in {path}")
                    action = action.reshape(-1, 7)
                if action.ndim != 2:
                    raise ValueError(f"Expected 2D negative action chunk, got shape {action.shape} in {path}")
                action_space = str(
                    row.get("adapter_state_negative_action_space")
                    or row.get("negative_target_action_space")
                    or "raw_hdf5"
                )
                for key in self._memory_lookup_keys(row.get("hdf5_path", ""), row.get("demo_key", ""), row["frame_start"]):
                    mapping[key] = (action, action_space)
        return mapping

    def _load_adapter_state_tokens_manifest(self, path: str, variant: str) -> dict:
        if not path:
            return {}
        if not os.path.exists(path):
            raise FileNotFoundError(f"memory_frame_manifest_path does not exist: {path}")
        mapping = {}
        expected_shape = (self.adapter_state_max_tokens, self.adapter_state_token_feature_dim)
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("memory_variant") != variant:
                    continue
                if "adapter_state_tokens" not in row:
                    if self.memory_frame_missing_policy == "error":
                        raise KeyError(
                            f"Missing adapter_state_tokens for variant={variant} in {path}. "
                            "Rebuild the manifest with the v1.5 typed-token fields."
                        )
                    continue
                tokens = np.asarray(row["adapter_state_tokens"], dtype=np.float32)
                if tokens.shape != expected_shape:
                    raise ValueError(
                        f"Expected adapter_state_tokens shape {expected_shape}, got {tokens.shape} in {path}"
                    )
                mask = np.asarray(row.get("adapter_state_token_mask", []), dtype=np.float32).reshape(-1)
                if mask.size == 0:
                    mask = (np.linalg.norm(tokens, axis=1) > 0).astype(np.float32)
                if mask.shape[0] != self.adapter_state_max_tokens:
                    raise ValueError(
                        f"Expected adapter_state_token_mask length {self.adapter_state_max_tokens}, "
                        f"got {mask.shape[0]} in {path}"
                    )
                entry = {"tokens": tokens, "mask": mask.astype(np.float32, copy=True)}
                for key in self._memory_lookup_keys(row.get("hdf5_path", ""), row.get("demo_key", ""), row["frame_start"]):
                    mapping[key] = entry
        return mapping

    def _lookup_memory_frame(self, episode_data: dict, relative_step_idx: int) -> np.ndarray:
        return self._lookup_memory_frame_from_mapping(
            self._memory_frame_by_key,
            episode_data,
            relative_step_idx,
            variant=self.memory_frame_variant,
        )

    def _lookup_memory_frame_negative(self, episode_data: dict, relative_step_idx: int) -> np.ndarray:
        if not self.return_memory_frame_negative:
            dim = self.adapter_state_dim if self.use_adapter_state and not self.use_memory_frame else self.memory_frame_dim
            return np.zeros(dim, dtype=np.float32)
        return self._lookup_memory_frame_from_mapping(
            self._memory_frame_negative_by_key,
            episode_data,
            relative_step_idx,
            variant=self.memory_frame_negative_variant,
        )

    def _lookup_adapter_state_tokens(
        self,
        episode_data: dict,
        relative_step_idx: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._lookup_adapter_state_tokens_from_mapping(
            self._adapter_state_tokens_by_key,
            episode_data,
            relative_step_idx,
            variant=self.memory_frame_variant,
        )

    def _lookup_adapter_state_tokens_negative(
        self,
        episode_data: dict,
        relative_step_idx: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.return_memory_frame_negative:
            return self._zero_adapter_state_tokens()
        return self._lookup_adapter_state_tokens_from_mapping(
            self._adapter_state_tokens_negative_by_key,
            episode_data,
            relative_step_idx,
            variant=self.memory_frame_negative_variant,
        )

    def _zero_adapter_state_tokens(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.zeros((self.adapter_state_max_tokens, self.adapter_state_token_feature_dim), dtype=np.float32),
            np.zeros(self.adapter_state_max_tokens, dtype=np.float32),
        )

    def _lookup_memory_slot_success_label(self, episode_data: dict, relative_step_idx: int) -> np.ndarray:
        if not self._uses_state_manifest():
            return np.asarray(-1.0, dtype=np.float32)
        hdf5_path = episode_data.get("hdf5_path", "")
        demo_key = episode_data.get("demo_key", "")
        for key in self._memory_lookup_keys(hdf5_path, demo_key, relative_step_idx):
            label = self._memory_slot_success_label_by_key.get(key)
            if label is not None:
                return label.copy()
        if self.memory_frame_missing_policy == "error":
            raise KeyError(
                "Missing slot-success label for "
                f"hdf5_path={hdf5_path}, demo_key={demo_key}, frame_start={relative_step_idx}. "
                "Build a complete memory manifest or disable the auxiliary slot-success objective."
            )
        return np.asarray(-1.0, dtype=np.float32)

    def _lookup_memory_sample_weight(self, episode_data: dict, relative_step_idx: int) -> np.ndarray:
        if not self._uses_state_manifest() or not self._memory_sample_weight_by_key:
            return np.asarray(1.0, dtype=np.float32)
        hdf5_path = episode_data.get("hdf5_path", "")
        demo_key = episode_data.get("demo_key", "")
        for key in self._memory_lookup_keys(hdf5_path, demo_key, relative_step_idx):
            weight = self._memory_sample_weight_by_key.get(key)
            if weight is not None:
                return weight.copy()
        return np.asarray(1.0, dtype=np.float32)

    def _lookup_memory_text(self, episode_data: dict, relative_step_idx: int) -> str | None:
        if not self._memory_text_by_key:
            return None
        hdf5_path = episode_data.get("hdf5_path", "")
        demo_key = episode_data.get("demo_key", "")
        for key in self._memory_lookup_keys(hdf5_path, demo_key, relative_step_idx):
            text = self._memory_text_by_key.get(key)
            if text is not None:
                return text
        return None

    def _lookup_adapter_state_negative_action(
        self,
        episode_data: dict,
        relative_step_idx: int,
        reference_action_chunk: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.use_adapter_state:
            return np.zeros_like(reference_action_chunk, dtype=np.float32), np.asarray(0.0, dtype=np.float32)
        hdf5_path = episode_data.get("hdf5_path", "")
        demo_key = episode_data.get("demo_key", "")
        action_entry = None
        for key in self._memory_lookup_keys(hdf5_path, demo_key, relative_step_idx):
            action_entry = self._adapter_state_negative_action_by_key.get(key)
            if action_entry is not None:
                break
        if action_entry is None:
            return np.zeros_like(reference_action_chunk, dtype=np.float32), np.asarray(0.0, dtype=np.float32)
        action, action_space = action_entry
        action = np.asarray(action, dtype=np.float32)
        if self.normalize_actions and action_space in {"raw", "raw_hdf5", "env_unnormalized"}:
            action = rescale_episode_data({"actions": action.copy()}, self.dataset_stats, "actions")
        if action.shape[0] < reference_action_chunk.shape[0]:
            pad = np.repeat(action[-1:, :], reference_action_chunk.shape[0] - action.shape[0], axis=0)
            action = np.concatenate([action, pad], axis=0)
        action = action[: reference_action_chunk.shape[0]]
        if action.shape[1] != reference_action_chunk.shape[1]:
            raise ValueError(
                f"Negative action dim mismatch: manifest has {action.shape[1]}, "
                f"dataset action has {reference_action_chunk.shape[1]}"
            )
        return action.astype(np.float32, copy=True), np.asarray(1.0, dtype=np.float32)

    def _lookup_memory_frame_from_mapping(
        self,
        mapping: dict,
        episode_data: dict,
        relative_step_idx: int,
        *,
        variant: str,
    ) -> np.ndarray:
        if not self._uses_state_manifest():
            return np.zeros(self.memory_frame_dim, dtype=np.float32)
        hdf5_path = episode_data.get("hdf5_path", "")
        demo_key = episode_data.get("demo_key", "")
        for key in self._memory_lookup_keys(hdf5_path, demo_key, relative_step_idx):
            frame = mapping.get(key)
            if frame is not None:
                return frame.copy()
        if self.memory_frame_missing_policy == "error":
            raise KeyError(
                "Missing memory frame for "
                f"hdf5_path={hdf5_path}, demo_key={demo_key}, frame_start={relative_step_idx}, "
                f"variant={variant}. Build a complete manifest or set "
                "memory_frame_filter_samples=True / memory_frame_missing_policy='zero' for diagnostics."
            )
        dim = self.adapter_state_dim if self.use_adapter_state and not self.use_memory_frame else self.memory_frame_dim
        return np.zeros(dim, dtype=np.float32)

    def _lookup_adapter_state_tokens_from_mapping(
        self,
        mapping: dict,
        episode_data: dict,
        relative_step_idx: int,
        *,
        variant: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.use_adapter_state_tokens:
            return self._zero_adapter_state_tokens()
        hdf5_path = episode_data.get("hdf5_path", "")
        demo_key = episode_data.get("demo_key", "")
        for key in self._memory_lookup_keys(hdf5_path, demo_key, relative_step_idx):
            entry = mapping.get(key)
            if entry is not None:
                return entry["tokens"].copy(), entry["mask"].copy()
        if self.memory_frame_missing_policy == "error":
            raise KeyError(
                "Missing adapter_state_tokens for "
                f"hdf5_path={hdf5_path}, demo_key={demo_key}, frame_start={relative_step_idx}, "
                f"variant={variant}. Rebuild the v1.5 manifest or set missing_policy='zero' for diagnostics."
            )
        return self._zero_adapter_state_tokens()

    def _uses_state_manifest(self) -> bool:
        return bool(self.use_memory_frame or self.use_adapter_state or self.use_adapter_state_tokens)

    def _choose_manifest_wam_sample_type(self, row: dict | None) -> str:
        if row is not None:
            for field in ("wam_sample_type", "sample_type"):
                value = str(row.get(field, "")).strip().lower()
                if value in {"policy", "demo", "world", "value"}:
                    return "policy" if value == "demo" else value

        draw = random.random()
        if draw < self.memory_manifest_policy_sample_prob:
            return "policy"
        draw -= self.memory_manifest_policy_sample_prob
        if draw < self.memory_manifest_world_sample_prob:
            return "world"
        return "value"

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        if getattr(self, "_manifest_sample_records", None):
            return len(self._manifest_sample_records)
        # Return pre-calculated epoch length (which already accounts for suite balancing if enabled)
        return self.epoch_length

    def __getitem__(self, idx):
        """
        Fetches images and action chunk sample by index.
        Returns action chunk rather than just single-step action.
        If the action chunk retrieval would go out of bounds, the last action is repeated however
        many times needed to fill up the chunk.

        Args:
            idx: Integer index to retrieve sample

        Returns:
            dict: Data sample: {
                video=images,
                actions=action chunk,
                t5_text_embeddings=text embedding,
                t5_text_mask=text embedding mask,
                fps=frames per second,
                padding_mask=padding mask,
                num_frames=number of frames per sequence,
                image_size=image size,
                proprio=proprio state,
                __key__=unique sample identifier,
            }
        """

        manifest_record = None
        if getattr(self, "_manifest_sample_records", None):
            manifest_record = self._manifest_sample_records[idx % len(self._manifest_sample_records)]
            manifest_wam_sample_type = self._choose_manifest_wam_sample_type(manifest_record)
            sample_type = "demo"
            rollout_data_mask = 1 if manifest_wam_sample_type in {"world", "value"} else 0
            rollout_data_success_mask = 1 if rollout_data_mask else 0
            relative_step_idx = int(manifest_record["_relative_step_idx"])
            episode_metadata = None
            if self.memory_manifest_lazy_load:
                episode_idx = -1
                episode_data = self._load_lazy_manifest_episode(manifest_record)
            else:
                episode_idx = int(manifest_record["_episode_idx"])
                episode_data = self.data[episode_idx]
            global_rollout_idx = -1
        else:
            manifest_wam_sample_type = ""
            # Determine which dataset to sample from based on index ranges
            # Layout of indices within dataset: [demos] [success rollouts] [failure rollouts]
            sample_type = determine_sample_type(idx, self.adjusted_demo_count, self.adjusted_success_rollout_count)

            rollout_data_mask = 1 if sample_type != "demo" else 0
            rollout_data_success_mask = 1 if sample_type == "success_rollout" else 0

        if manifest_record is None:
            if sample_type == "demo":
                # Get demonstration sample
                global_step_idx = idx % self.num_steps
                # Using global step index, get episode index and relative step index within that episode
                episode_idx, relative_step_idx = self._step_to_episode_map[global_step_idx]
                episode_metadata = None
                episode_data = self.data[episode_idx]
                global_rollout_idx = -1  # Not applicable for demonstration data
            elif sample_type == "success_rollout":
                # Success rollout sample
                success_idx = idx - self.adjusted_demo_count  # Index within success rollouts section
                global_rollout_idx = success_idx % self._rollout_success_total_steps
                episode_idx, relative_step_idx = self._rollout_success_step_to_episode_map[global_rollout_idx]
                # Lazy load from HDF5 file
                episode_metadata = self.rollout_episode_metadata[episode_idx]
                episode_data = self._load_rollout_episode_data(episode_metadata)
            else:
                # Failure rollout sample
                failure_idx = (
                    idx - self.adjusted_demo_count - self.adjusted_success_rollout_count
                )  # Index within failure rollouts section
                global_rollout_idx = failure_idx % self._rollout_failure_total_steps
                episode_idx, relative_step_idx = self._rollout_failure_step_to_episode_map[global_rollout_idx]
                # Lazy load from HDF5 file
                episode_metadata = self.rollout_episode_metadata[episode_idx]
                episode_data = self._load_rollout_episode_data(episode_metadata)

        # If returning value function samples, randomly choose whether this sample is for
        # world model training or value function training
        is_world_model_sample = False
        is_value_function_sample = False
        if manifest_record is not None:
            is_world_model_sample = manifest_wam_sample_type == "world"
            is_value_function_sample = manifest_wam_sample_type == "value"
        elif sample_type != "demo":
            if self.return_value_function_returns:
                p_world_model = 0.5
                if random.random() < p_world_model:
                    is_world_model_sample = True
                    is_value_function_sample = False
                else:
                    is_world_model_sample = False
                    is_value_function_sample = True
            else:
                is_world_model_sample = True
                is_value_function_sample = False

        # Calculate future frame index if needed
        future_frame_idx = relative_step_idx + self.chunk_size
        max_possible_idx = episode_data["num_steps"] - 1
        if future_frame_idx > max_possible_idx:
            future_frame_idx = max_possible_idx

        # Handle JPEG decompression for rollout data if needed
        decompressed_images = {}
        decompressed_wrist_images = {}
        frames_needed = {relative_step_idx, future_frame_idx}
        for frame_idx in frames_needed:
            if sample_type != "demo" and episode_data["is_jpeg"]:
                # Decompress JPEG frames
                decompressed_images[frame_idx] = decode_single_jpeg_frame(episode_data["images"][frame_idx])
                decompressed_wrist_images[frame_idx] = decode_single_jpeg_frame(episode_data["wrist_images"][frame_idx])
            else:
                # Use images as-is
                decompressed_images[frame_idx] = episode_data["images"][frame_idx]
                decompressed_wrist_images[frame_idx] = episode_data["wrist_images"][frame_idx]

        # Initialize list to store all images
        image_list = []
        current_sequence_idx = 0  # Used to track which sequence of images we are on

        # Get blank array for the first input frame (needed for the tokenizer)
        # Do not duplicate this image
        first_input_image = np.expand_dims(np.zeros_like(decompressed_images[relative_step_idx]), axis=0)
        image_list.append(first_input_image)
        current_sequence_idx += 1

        # Add proprio state if using proprio
        if self.use_proprio:
            proprio = episode_data["proprio"][relative_step_idx]
            image = decompressed_images[relative_step_idx]
            # Proprio values will be injected into latent diffusion sequence later
            # For now just add blank image
            blank_image = np.zeros_like(decompressed_images[relative_step_idx])
            blank_image = duplicate_array(blank_image, total_num_copies=self.num_duplicates_per_image)
            image_list.append(blank_image)
            current_proprio_latent_idx = current_sequence_idx
            current_sequence_idx += 1

        # Add WAM memory frame if enabled. The authoritative persistent state is
        # maintained outside the WAM; this is only the adapter output M_t.
        memory_frame = self._lookup_memory_frame(episode_data, relative_step_idx)
        memory_frame_negative = self._lookup_memory_frame_negative(episode_data, relative_step_idx)
        adapter_state = (
            memory_frame.astype(np.float32, copy=True)
            if self.use_adapter_state
            else np.zeros(self.adapter_state_dim, dtype=np.float32)
        )
        adapter_state_negative = (
            memory_frame_negative.astype(np.float32, copy=True)
            if self.use_adapter_state
            else np.zeros(self.adapter_state_dim, dtype=np.float32)
        )
        adapter_state_tokens, adapter_state_token_mask = self._lookup_adapter_state_tokens(
            episode_data,
            relative_step_idx,
        )
        adapter_state_tokens_negative, adapter_state_token_mask_negative = self._lookup_adapter_state_tokens_negative(
            episode_data,
            relative_step_idx,
        )
        slot_success_label = self._lookup_memory_slot_success_label(episode_data, relative_step_idx)
        sample_weight = self._sample_weight_from_manifest_row(manifest_record)
        if sample_weight is None:
            sample_weight = self._lookup_memory_sample_weight(episode_data, relative_step_idx)
        grpo_fields = self._grpo_fields_from_manifest_row(manifest_record)
        if self.use_memory_frame:
            blank_image = np.zeros_like(decompressed_images[relative_step_idx])
            blank_image = duplicate_array(blank_image, total_num_copies=self.num_duplicates_per_image)
            image_list.append(blank_image)
            memory_frame_latent_idx = current_sequence_idx
            current_sequence_idx += 1

        # Add wrist image if using wrist images
        if self.use_wrist_images:
            wrist_image = decompressed_wrist_images[relative_step_idx]
            # Duplicate wrist image
            wrist_image = duplicate_array(wrist_image, total_num_copies=self.num_duplicates_per_image)
            image_list.append(wrist_image)
            current_wrist_image_latent_idx = current_sequence_idx
            current_sequence_idx += 1

        # Add current third-person image
        if self.use_third_person_images:
            current_image = decompressed_images[relative_step_idx]
            current_image = duplicate_array(current_image, total_num_copies=self.num_duplicates_per_image)
            image_list.append(current_image)
            current_image_latent_idx = current_sequence_idx
            current_sequence_idx += 1

        # Add blank image for action chunk
        blank_image = np.zeros_like(decompressed_images[relative_step_idx])
        # Duplicate blank image
        blank_image = duplicate_array(blank_image, total_num_copies=self.num_duplicates_per_image)
        image_list.append(blank_image)
        action_latent_idx = current_sequence_idx
        current_sequence_idx += 1

        # Add future proprio
        if self.use_proprio:
            future_proprio = episode_data["proprio"][future_frame_idx]
            # Not using proprio image; proprio values will be injected into latent diffusion sequence later
            # For now just add blank image
            blank_image = np.zeros_like(decompressed_images[relative_step_idx])
            blank_image = duplicate_array(blank_image, total_num_copies=self.num_duplicates_per_image)
            image_list.append(blank_image)
            future_proprio_latent_idx = current_sequence_idx
            current_sequence_idx += 1

        # Add future wrist image
        if self.use_wrist_images:
            future_wrist_image = decompressed_wrist_images[future_frame_idx]
            future_wrist_image = duplicate_array(future_wrist_image, total_num_copies=self.num_duplicates_per_image)
            image_list.append(future_wrist_image)
            future_wrist_image_latent_idx = current_sequence_idx
            current_sequence_idx += 1

        # Add future primary image
        if self.use_third_person_images:
            future_image = decompressed_images[future_frame_idx]
            future_image = duplicate_array(future_image, total_num_copies=self.num_duplicates_per_image)
            image_list.append(future_image)
            future_image_latent_idx = current_sequence_idx
            current_sequence_idx += 1

        # Add blank value image
        if self.return_value_function_returns:
            value_image = np.zeros_like(decompressed_images[relative_step_idx])
            value_image = duplicate_array(value_image, total_num_copies=self.num_duplicates_per_image)
            image_list.append(value_image)
            value_latent_idx = current_sequence_idx
            current_sequence_idx += 1

        # Stack images and preprocess
        images = np.concatenate(image_list, axis=0)
        images = preprocess_image(
            images,
            final_image_size=self.final_image_size,
            normalize_images=self.normalize_images,
            use_image_aug=self.use_image_aug,
            stronger_image_aug=self.use_stronger_image_aug,
        )

        # Calculate how many actions we can get from the current index
        action_chunk = get_action_chunk_with_padding(
            actions=episode_data["actions"],
            relative_step_idx=relative_step_idx,
            chunk_size=self.chunk_size,
            num_steps=episode_data["num_steps"],
        )
        action_chunk = self._target_action_from_manifest_row(manifest_record, action_chunk)
        adapter_state_negative_action, adapter_state_negative_action_valid = (
            self._lookup_adapter_state_negative_action(episode_data, relative_step_idx, action_chunk)
        )

        # Return the next action chunk as well
        # Calculate how many actions we can get from the current index
        next_relative_step_idx = min(relative_step_idx + self.chunk_size, episode_data["num_steps"] - 1)
        next_action_chunk = get_action_chunk_with_padding(
            actions=episode_data["actions"],
            relative_step_idx=next_relative_step_idx,
            chunk_size=self.chunk_size,
            num_steps=episode_data["num_steps"],
        )

        # Get return for value function prediction
        if self.return_value_function_returns:
            return_timestep = future_frame_idx
            if episode_metadata is not None:
                value_function_return = episode_metadata["returns"][return_timestep]
            else:
                value_function_return = episode_data["returns"][return_timestep]
        else:
            value_function_return = float("-100")  # Just a placeholder

        # Calculate next future frame index if needed
        next_future_frame_idx = next_relative_step_idx + self.chunk_size
        max_possible_idx = episode_data["num_steps"] - 1
        if next_future_frame_idx > max_possible_idx:
            next_future_frame_idx = max_possible_idx

        # Return the next value function return as well
        if self.return_value_function_returns:
            return_timestep = next_future_frame_idx
            if episode_metadata is not None:
                next_value_function_return = episode_metadata["returns"][return_timestep]
            else:
                next_value_function_return = episode_data["returns"][return_timestep]
        else:
            next_value_function_return = float("-100")  # Just a placeholder

        text_key = self._lookup_memory_text(episode_data, relative_step_idx) or episode_data["command"]
        sample_dict = {
            "video": images,
            "actions": action_chunk,
            "t5_text_embeddings": torch.squeeze(self._lookup_t5_text_embedding(text_key, manifest_record)),
            "t5_text_mask": torch.ones(512, dtype=torch.int64),  # Just copying what others have done in this codebase
            "fps": 16,  # Just set to some fixed value since we aren't generating videos anyway
            "padding_mask": torch.zeros(
                1, self.final_image_size, self.final_image_size
            ),  # Just copying what others have done in this codebase
            "image_size": self.final_image_size
            * torch.ones(
                4
            ),  # Just copying what others have done in this codebase; important because it shows up as model input
            "proprio": proprio if self.use_proprio else np.zeros_like(episode_data["proprio"][relative_step_idx]),
            "future_proprio": (
                future_proprio if self.use_proprio else np.zeros_like(episode_data["proprio"][future_frame_idx])
            ),
            "memory_frame": memory_frame,
            "memory_frame_negative": memory_frame_negative,
            "adapter_state": adapter_state,
            "adapter_state_negative": adapter_state_negative,
            "adapter_state_tokens": adapter_state_tokens,
            "adapter_state_token_mask": adapter_state_token_mask,
            "adapter_state_tokens_negative": adapter_state_tokens_negative,
            "adapter_state_token_mask_negative": adapter_state_token_mask_negative,
            "adapter_state_negative_action": adapter_state_negative_action,
            "adapter_state_negative_action_valid": adapter_state_negative_action_valid,
            "memory_frame_negative_variant": self.memory_frame_negative_variant,
            "memory_frame_validity_label": 1.0,
            "slot_success_label": slot_success_label,
            "slot_success_label_valid": float(bool(slot_success_label >= 0.0)),
            "sample_weight": sample_weight,
            "grpo_advantage": grpo_fields["grpo_advantage"],
            "grpo_old_logprob": grpo_fields["grpo_old_logprob"],
            "grpo_reward": grpo_fields["grpo_reward"],
            "grpo_valid": grpo_fields["grpo_valid"],
            "__key__": (
                manifest_record.get("record_id")
                or manifest_record.get("candidate_id")
                or idx
                if manifest_record is not None
                else idx
            ),  # Unique sample identifier (required for callbacks)
            "rollout_data_mask": rollout_data_mask,
            "rollout_data_success_mask": rollout_data_success_mask,
            "world_model_sample_mask": 1 if is_world_model_sample else 0,
            "value_function_sample_mask": 1 if is_value_function_sample else 0,
            "global_rollout_idx": global_rollout_idx,
            "action_latent_idx": action_latent_idx,
            "value_latent_idx": value_latent_idx if self.return_value_function_returns else -1,
            "current_proprio_latent_idx": current_proprio_latent_idx if self.use_proprio else -1,
            "memory_frame_latent_idx": memory_frame_latent_idx if self.use_memory_frame else -1,
            "current_wrist_image_latent_idx": current_wrist_image_latent_idx if self.use_wrist_images else -1,
            "current_image_latent_idx": current_image_latent_idx if self.use_third_person_images else -1,
            "future_proprio_latent_idx": future_proprio_latent_idx if self.use_proprio else -1,
            "future_wrist_image_latent_idx": future_wrist_image_latent_idx if self.use_wrist_images else -1,
            "future_image_latent_idx": future_image_latent_idx if self.use_third_person_images else -1,
            "value_function_return": value_function_return,
            "next_action_chunk": next_action_chunk,
            "next_value_function_return": next_value_function_return,
        }

        return sample_dict


def create_augmentation_visualization(
    data_dir: str,
    t5_text_embeddings_path: str,
    fixed_idx: int = 100,
    num_augmentations: int = 50,
    output_dir: str = "./temp",
):
    """
    Create MP4 videos visualizing the distribution of augmentations for a fixed data point.

    Args:
        data_dir (str): Path to the dataset directory
        t5_text_embeddings_path (str): Path to T5 embeddings file
        fixed_idx (int): Index of the data point to apply augmentations to
        num_augmentations (int): Number of different augmentations to sample
        output_dir (str): Directory to save the visualization videos
    """
    print(f"\nCreating augmentation visualization with {num_augmentations} samples...")

    # Create a dataset instance with augmentations enabled
    aug_dataset = LIBERODataset(
        data_dir=data_dir,
        chunk_size=16,
        t5_text_embeddings_path=t5_text_embeddings_path,
        normalize_images=False,
        normalize_actions=True,
        use_image_aug=True,  # Enable augmentations
        use_wrist_images=True,
        use_proprio=True,
        normalize_proprio=True,
        num_duplicates_per_image=1,
        use_stronger_image_aug=True,
    )

    # Collect different augmentations of the same data point
    augmented_samples = []

    print(f"Generating {num_augmentations} augmentations for data point {fixed_idx}...")
    for aug_idx in tqdm(range(num_augmentations)):
        sample = aug_dataset[fixed_idx]
        augmented_samples.append(sample)

    # Extract images from all augmented samples and organize them
    # Each sample has shape (C, T, H, W) where T is number of frames
    all_augmented_videos = []
    for sample in augmented_samples:
        video = sample["video"].permute(1, 2, 3, 0).numpy()  # (T, H, W, C)
        all_augmented_videos.append(video)

    # Stack all augmented videos: (num_augmentations, T, H, W, C)
    all_augmented_videos = np.stack(all_augmented_videos, axis=0)

    # Get dimensions
    num_augs, num_frames, height, width, channels = all_augmented_videos.shape
    print(f"Augmented video array shape: {all_augmented_videos.shape}")

    # Create video frames for each frame type
    frame_names = [
        "blank_input",
        "proprio",
        "wrist",
        "current_view",
        "future_proprio",
        "future_wrist",
        "future_view",
        "blank_action",
    ]
    if not aug_dataset.use_proprio:
        frame_names.remove("proprio")
    if not aug_dataset.use_wrist_images:
        frame_names.remove("wrist")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Create MP4 videos for each frame type
    for frame_idx in range(min(num_frames, len(frame_names))):
        frame_name = frame_names[frame_idx] if frame_idx < len(frame_names) else f"frame_{frame_idx}"

        # Skip blank frames for visualization
        if "blank" in frame_name:
            continue

        print(f"Creating video for {frame_name}...")

        # Extract frames for this frame type across all augmentations
        frames_for_video = []
        for aug_idx in range(num_augs):
            frame = all_augmented_videos[aug_idx, frame_idx]  # (H, W, C)
            frames_for_video.append(frame)

        # Save as MP4 video
        video_path = os.path.join(output_dir, f"augmentation_visualization_{frame_name}.mp4")

        # Convert to uint8 if needed
        frames_array = np.stack(frames_for_video, axis=0)  # (num_augs, H, W, C)
        if frames_array.dtype != np.uint8:
            frames_array = frames_array.astype(np.uint8)

        # Save video with slower frame rate to better see the augmentations
        imageio.mimsave(video_path, frames_array, fps=5, macro_block_size=None)
        print(f"Saved augmentation visualization video: {video_path}")

    # Also create a combined video showing all frame types side by side
    print("Creating combined video with all frame types...")

    # Only use non-blank frames
    valid_frame_indices = []
    valid_frame_names = []
    for frame_idx in range(min(num_frames, len(frame_names))):
        frame_name = frame_names[frame_idx] if frame_idx < len(frame_names) else f"frame_{frame_idx}"
        if "blank" not in frame_name:
            valid_frame_indices.append(frame_idx)
            valid_frame_names.append(frame_name)

    if len(valid_frame_indices) > 0:
        combined_frames = []
        for aug_idx in range(num_augs):
            # Extract valid frames for this augmentation
            frames_to_combine = []
            for frame_idx in valid_frame_indices:
                frame = all_augmented_videos[aug_idx, frame_idx]  # (H, W, C)
                frames_to_combine.append(frame)

            # Concatenate frames horizontally
            combined_frame = np.concatenate(frames_to_combine, axis=1)  # (H, W*num_frames, C)
            combined_frames.append(combined_frame)

        # Save combined video
        combined_frames_array = np.stack(combined_frames, axis=0)  # (num_augs, H, W*num_frames, C)
        if combined_frames_array.dtype != np.uint8:
            combined_frames_array = combined_frames_array.astype(np.uint8)

        combined_video_path = os.path.join(output_dir, "augmentation_visualization_combined.mp4")
        imageio.mimsave(combined_video_path, combined_frames_array, fps=5, macro_block_size=None)
        print(f"Saved combined augmentation visualization video: {combined_video_path}")
        print(f"Combined video shows frames in order: {' | '.join(valid_frame_names)}")

    print("Augmentation visualization complete!")


if __name__ == "__main__":
    dataset = LIBERODataset(
        data_dir="users/user/data/libero_regen",  # Successful demos
        t5_text_embeddings_path="users/user/data/libero_regen/t5_embeddings.pkl",
        chunk_size=16,
        use_image_aug=True,
        use_wrist_images=True,
        use_proprio=True,
        normalize_proprio=True,
        normalize_actions=True,
        num_duplicates_per_image=4,  # WAN 2.1 tokenizer: 4 images per latent frame
        use_stronger_image_aug=True,
        rollout_data_dir="users/user/data/libero_regen_rollout_data/",  # All demo rollouts (successes + failures)
        demonstration_sampling_prob=0.5,
        success_rollout_sampling_prob=0.5,
        return_value_function_returns=True,
        gamma=0.99,
    )

    # Fetch a sample
    np.set_printoptions(formatter={"float": lambda x: "{0:0.3f}".format(x)})
    idx = 50
    sample = dataset[idx]
    print(f"\nImages shape, dtype: {sample['video'].shape, sample['video'].dtype}")
    print(f"Actions shape, dtype: {sample['actions'].shape, sample['actions'].dtype}")
    print(f"Actions:\n{sample['actions']}")
    print(f"T5 text embeddings shape, dtype: {sample['t5_text_embeddings'].shape, sample['t5_text_embeddings'].dtype}")
    print(f"T5 text embeddings:\n{sample['t5_text_embeddings']}")
    print(f"Unique commands: {dataset.unique_commands}")

    # Fetch more samples and save sample images
    os.makedirs("./temp", exist_ok=True)
    for _ in range(50):
        global_step_index = random.randint(0, len(dataset) - 1)
        sample = dataset[global_step_index]
        images = sample["video"].permute(1, 2, 3, 0).numpy()
        for i in range(images.shape[0]):
            img_np = images[i]
            image_path = f"./temp/video__global_step_index_{global_step_index}__is_rollout={sample['rollout_data_mask']}__global_rollout_idx={sample['global_rollout_idx']}__is_success={sample['rollout_data_success_mask']}__value_function_return={sample['value_function_return']:.4f}__frame_idx={i}.png"
            Image.fromarray(img_np).save(image_path)
            print(f"Saved image at path: {image_path}")

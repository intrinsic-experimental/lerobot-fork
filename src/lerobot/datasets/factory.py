#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import logging
import math
from pathlib import Path
from pprint import pformat

import torch

from lerobot.configs import PreTrainedConfig
from lerobot.configs.rewards import RewardModelConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.transforms import ImageTransforms
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_IMAGE, OBS_PREFIX, OBS_STATE, REWARD

from .dataset_metadata import LeRobotDatasetMetadata
from .lerobot_dataset import LeRobotDataset
from .multi_dataset import MultiLeRobotDataset
from .storage import DEFAULT_STORAGE_FORMAT, load_dataset_metadata
from .streaming_dataset import StreamingLeRobotDataset
from .tensor_shards_dataset import (
    TensorShardsDatasetMetadata,
    TensorShardsLeRobotDataset,
    is_tensor_shards_root,
)
from .utils import resolve_episode_indices


def _load_tensor_shards_key_mapping(cfg: TrainPipelineConfig) -> dict[str, str] | None:
    path = getattr(cfg.dataset, "key_mapping_path", None)
    if not path:
        return None
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"key_mapping_path {path!r} must contain a JSON object.")
    return {str(k): str(v) for k, v in raw.items()}


def resolve_delta_timestamps(
    cfg: PreTrainedConfig | RewardModelConfig,
    ds_meta: LeRobotDatasetMetadata,
    rename_map: dict[str, str] | None = None,
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the config.

    Args:
        cfg (PreTrainedConfig | RewardModelConfig): The config to read delta_indices from. Both
            ``PreTrainedConfig`` and concrete ``RewardModelConfig`` subclasses expose the
            ``{observation,action,reward}_delta_indices`` properties used below.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    # Only policies that opt into modality-specific history (currently Pi05 with MEM)
    # define these; everything else falls back to the shared observation indices.
    explicit_image_indices = getattr(cfg, "image_observation_delta_indices", None)
    image_indices = (
        explicit_image_indices if explicit_image_indices is not None else cfg.observation_delta_indices
    )
    explicit_state_indices = getattr(cfg, "state_observation_delta_indices", None)
    state_indices = (
        explicit_state_indices if explicit_state_indices is not None else cfg.observation_delta_indices
    )

    delta_timestamps = {}
    matched_image_keys = []
    for key in ds_meta.features:
        policy_key = (rename_map or {}).get(key, key)
        if policy_key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if policy_key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        # `OBS_IMAGE` matches both the `observation.image` and `observation.images.<cam>`
        # conventions; matching `OBS_IMAGES` alone would silently give singular-key
        # datasets no image history at all.
        if policy_key.startswith(OBS_IMAGE):
            indices = image_indices
            matched_image_keys.append(key)
        elif policy_key == OBS_STATE:
            indices = state_indices
        else:
            indices = cfg.observation_delta_indices if policy_key.startswith(OBS_PREFIX) else None
        if indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in indices]

    # A policy asking for an image history that no dataset key can supply would train
    # on single frames without any error, so fail instead of degrading silently.
    if explicit_image_indices is not None and len(explicit_image_indices) > 1 and not matched_image_keys:
        raise ValueError(
            f"{type(cfg).__name__} requests {len(explicit_image_indices)} history frames per camera, but no "
            f"dataset feature maps to an image key. Dataset features: {sorted(ds_meta.features)}. "
            "Image keys must be named `observation.image*` after applying `--rename_map`."
        )

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps


def make_dataset(cfg: TrainPipelineConfig) -> LeRobotDataset | MultiLeRobotDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """
    image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )

    if isinstance(cfg.dataset.repo_id, str):
        if is_tensor_shards_root(cfg.dataset.root):
            key_mapping = _load_tensor_shards_key_mapping(cfg)
            ds_meta = TensorShardsDatasetMetadata(
                cfg.dataset.repo_id,
                cfg.dataset.root,
                key_mapping=key_mapping,
            )
            delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, ds_meta, cfg.rename_map)
            split_episodes = (
                ds_meta.resolve_split_episodes(cfg.dataset.split)
                if cfg.dataset.split is not None and cfg.dataset.episodes is None
                else cfg.dataset.episodes
            )
            episodes = resolve_episode_indices(
                split_episodes, ds_meta.total_episodes, cfg.dataset.exclude_episodes
            )
            dataset = TensorShardsLeRobotDataset(
                cfg.dataset.repo_id,
                cfg.dataset.root,
                episodes=episodes,
                key_mapping=key_mapping,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                tolerance_s=cfg.tolerance_s,
                return_uint8=True,
            )
        else:
            # Storage-aware loader: same as LeRobotDatasetMetadata(...), plus support
            # for datasets whose root is an object-store URI (e.g. ``hf://``).
            ds_meta = load_dataset_metadata(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                revision=cfg.dataset.revision,
                repo_type=cfg.dataset.repo_type,
            )
            delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, ds_meta, cfg.rename_map)
            episodes = resolve_episode_indices(
                cfg.dataset.episodes, ds_meta.total_episodes, cfg.dataset.exclude_episodes
            )
            if cfg.dataset.streaming and ds_meta.storage_format != DEFAULT_STORAGE_FORMAT:
                raise ValueError(
                    f"dataset.streaming=True is not supported for storage_format="
                    f"{ds_meta.storage_format!r}: StreamingLeRobotDataset only reads the default "
                    f"{DEFAULT_STORAGE_FORMAT!r} layout. Note that some formats (e.g. 'lance') "
                    "support remote map-style access without streaming mode."
                )
            if not cfg.dataset.streaming:
                if cfg.dataset.repo_type == "bucket" and ds_meta.storage_format == DEFAULT_STORAGE_FORMAT:
                    raise ValueError(
                        f"repo_type='bucket' is streaming-only for the default {DEFAULT_STORAGE_FORMAT!r} "
                        "storage format: set dataset.streaming=true to train from an HF Storage Bucket."
                    )
                dataset = LeRobotDataset(
                    cfg.dataset.repo_id,
                    root=cfg.dataset.root,
                    episodes=episodes,
                    delta_timestamps=delta_timestamps,
                    image_transforms=image_transforms,
                    revision=cfg.dataset.revision,
                    video_backend=cfg.dataset.video_backend,
                    return_uint8=True,
                    depth_output_unit=cfg.dataset.depth_output_unit,
                    tolerance_s=cfg.tolerance_s,
                    repo_type=cfg.dataset.repo_type,
                )
            else:
                dataset = StreamingLeRobotDataset(
                    cfg.dataset.repo_id,
                    root=cfg.dataset.root,
                    episodes=episodes,
                    delta_timestamps=delta_timestamps,
                    image_transforms=image_transforms,
                    revision=cfg.dataset.revision,
                    max_num_shards=cfg.num_workers,
                    tolerance_s=cfg.tolerance_s,
                    return_uint8=True,
                    repo_type=cfg.dataset.repo_type,
                )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
        dataset = MultiLeRobotDataset(
            cfg.dataset.repo_id,
            # TODO(aliberts): add proper support for multi dataset
            # delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=cfg.dataset.video_backend,
        )
        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )

    if cfg.dataset.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            if key in dataset.meta.depth_keys:
                continue  # Exclude depth keys from ImageNet stats
            dataset.meta.stats.setdefault(key, {})
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    return dataset


def make_train_eval_datasets(
    cfg: TrainPipelineConfig,
) -> tuple[LeRobotDataset | MultiLeRobotDataset, LeRobotDataset | None]:
    """Create train and optional eval datasets by episode-level splits.

    Resolution order:
    1. If ``cfg.dataset.eval_split_name`` is set (e.g. ``"val"`` for a ``tensor_shards``
       manifest), loads the pre-defined episode-level split from ``manifest.json`` and
       verifies zero episode overlap with the training split.
    2. Otherwise, if ``cfg.dataset.eval_split > 0.0``, holds out the last
       ``ceil(n_episodes * eval_split)`` episodes per task.
    3. Otherwise returns ``(full_dataset, None)``.
    """
    full_dataset = make_dataset(cfg)

    if cfg.dataset.eval_split_name is not None:
        if not isinstance(full_dataset, TensorShardsLeRobotDataset):
            raise ValueError(
                "dataset.eval_split_name is only supported for tensor_shards datasets "
                f"(got {type(full_dataset).__name__})."
            )
        manifest_structure = str(full_dataset.meta.manifest.get("structure", "episodic")).lower()
        if manifest_structure != "episodic":
            raise ValueError(
                f"dataset.eval_split_name requires an episodic tensor_shards manifest so train/val "
                f"splits stay on whole episode boundaries (got structure={manifest_structure!r})."
            )
        raw_eval_episodes = full_dataset.meta.resolve_split_episodes(cfg.dataset.eval_split_name)
        eval_episodes = resolve_episode_indices(
            raw_eval_episodes,
            full_dataset.meta.total_episodes,
            cfg.dataset.exclude_episodes,
        )
        if not eval_episodes:
            raise ValueError(
                f"eval_split_name={cfg.dataset.eval_split_name!r} resolved to 0 episodes "
                "after applying exclude_episodes."
            )
        train_episodes = (
            full_dataset.episodes
            if full_dataset.episodes is not None
            else list(range(full_dataset.meta.total_episodes))
        )
        overlap = sorted(set(train_episodes) & set(eval_episodes))
        if overlap:
            raise ValueError(
                f"Training episodes overlap with eval_split_name={cfg.dataset.eval_split_name!r} "
                f"({len(overlap)} shared episodes, e.g. {overlap[:5]}). "
                "Set dataset.split (e.g. --dataset.split=train) so train and eval splits are disjoint."
            )
        delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, full_dataset.meta, cfg.rename_map)
        key_mapping = _load_tensor_shards_key_mapping(cfg)
        eval_dataset = TensorShardsLeRobotDataset(
            cfg.dataset.repo_id,
            cfg.dataset.root,
            episodes=eval_episodes,
            key_mapping=key_mapping,
            delta_timestamps=delta_timestamps,
            image_transforms=None,
            tolerance_s=cfg.tolerance_s,
            return_uint8=True,
        )
        if cfg.dataset.use_imagenet_stats:
            for key in eval_dataset.meta.camera_keys:
                if key in eval_dataset.meta.depth_keys:
                    continue
                eval_dataset.meta.stats.setdefault(key, {})
                for stats_type, stats in IMAGENET_STATS.items():
                    eval_dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)
        logging.info(
            f"Loaded manifest episode splits: train={full_dataset.num_episodes} episodes "
            f"({full_dataset.num_frames} frames, split={cfg.dataset.split!r}), "
            f"eval={eval_dataset.num_episodes} episodes ({eval_dataset.num_frames} frames, "
            f"eval_split_name={cfg.dataset.eval_split_name!r})"
        )
        return full_dataset, eval_dataset

    if cfg.dataset.eval_split == 0.0:
        return full_dataset, None

    base_episodes = (
        full_dataset.episodes if full_dataset.episodes is not None else list(range(full_dataset.num_episodes))
    )

    episode_tasks = full_dataset.meta.episodes["tasks"]
    task_to_episodes: dict[str, list[int]] = {}
    for ep_idx in base_episodes:
        task_key = episode_tasks[ep_idx][0] if episode_tasks[ep_idx] else ""
        task_to_episodes.setdefault(task_key, []).append(ep_idx)

    train_episodes, eval_episodes = [], []
    for eps in task_to_episodes.values():
        n_eval = math.ceil(len(eps) * cfg.dataset.eval_split)
        train_episodes.extend(eps[: len(eps) - n_eval])
        eval_episodes.extend(eps[len(eps) - n_eval :])

    if not train_episodes:
        raise ValueError(
            f"eval_split={cfg.dataset.eval_split} leaves 0 training episodes from {len(base_episodes)} total."
        )

    logging.info(
        f"Train/eval split: {len(train_episodes)} train, {len(eval_episodes)} eval "
        f"(eval_split={cfg.dataset.eval_split}, {len(task_to_episodes)} tasks)"
    )

    delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, full_dataset.meta, cfg.rename_map)

    train_image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )

    if isinstance(full_dataset, TensorShardsLeRobotDataset):
        key_mapping = _load_tensor_shards_key_mapping(cfg)
        train_dataset = TensorShardsLeRobotDataset(
            cfg.dataset.repo_id,
            cfg.dataset.root,
            episodes=train_episodes,
            key_mapping=key_mapping,
            delta_timestamps=delta_timestamps,
            image_transforms=train_image_transforms,
            tolerance_s=cfg.tolerance_s,
            return_uint8=True,
        )
        eval_dataset = TensorShardsLeRobotDataset(
            cfg.dataset.repo_id,
            cfg.dataset.root,
            episodes=eval_episodes,
            key_mapping=key_mapping,
            delta_timestamps=delta_timestamps,
            image_transforms=None,
            tolerance_s=cfg.tolerance_s,
            return_uint8=True,
        )
    else:
        train_dataset = LeRobotDataset(
            cfg.dataset.repo_id,
            root=cfg.dataset.root,
            episodes=train_episodes,
            delta_timestamps=delta_timestamps,
            image_transforms=train_image_transforms,
            depth_output_unit=cfg.dataset.depth_output_unit,
            revision=cfg.dataset.revision,
            video_backend=cfg.dataset.video_backend,
            return_uint8=True,
            tolerance_s=cfg.tolerance_s,
            repo_type=cfg.dataset.repo_type,
        )

        eval_dataset = LeRobotDataset(
            cfg.dataset.repo_id,
            root=cfg.dataset.root,
            episodes=eval_episodes,
            delta_timestamps=delta_timestamps,
            image_transforms=None,
            depth_output_unit=cfg.dataset.depth_output_unit,
            revision=cfg.dataset.revision,
            video_backend=cfg.dataset.video_backend,
            return_uint8=True,
            tolerance_s=cfg.tolerance_s,
            repo_type=cfg.dataset.repo_type,
        )

    if cfg.dataset.use_imagenet_stats:
        for ds in (train_dataset, eval_dataset):
            for key in ds.meta.camera_keys:
                if key in ds.meta.depth_keys:
                    continue
                ds.meta.stats.setdefault(key, {})
                for stats_type, stats in IMAGENET_STATS.items():
                    ds.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    return train_dataset, eval_dataset

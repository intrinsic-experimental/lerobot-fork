#!/usr/bin/env python
"""Hermetic tests for ``TensorShardsLeRobotDataset`` and ACT / Diffusion training."""

from __future__ import annotations

import io
import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from array_record.python import array_record_module as ar_mod
from PIL import Image
from torch.utils.data import DataLoader

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import (
    EpisodeAwareSampler,
    TensorShardsDatasetMetadata,
    TensorShardsLeRobotDataset,
    is_tensor_shards_root,
    make_train_eval_datasets,
)
from lerobot.datasets import tensor_record_pb2
from lerobot.datasets import tensor_shards_dataset as ts_mod
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn


def _pack_tensor_record(
    record: Mapping[str, Any],
    *,
    image_encodings: Mapping[str, str] | None = None,
) -> bytes:
    """Test-only helper that serializes a flat dict into ``TensorRecord`` protobuf bytes."""
    encodings = image_encodings or {}
    msg = tensor_record_pb2.TensorRecord()
    for key, value in record.items():
        field = msg.fields[key]
        if isinstance(value, str):
            field.text = value
            continue
        arr = np.asarray(value)
        codec = encodings.get(key, "raw").lower()
        if codec in ("jpeg", "png", "webp"):
            encode_arr = arr[:, :, 0] if (arr.ndim == 3 and arr.shape[2] == 1) else arr
            pil_img = Image.fromarray(np.ascontiguousarray(encode_arr))
            buf = io.BytesIO()
            pil_img.save(buf, format=codec.upper())
            field.image.codec = codec
            field.image.dtype = arr.dtype.name
            field.image.shape.extend(int(d) for d in arr.shape)
            field.image.data = buf.getvalue()
        else:
            le_dtype = arr.dtype.newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
            contig = np.ascontiguousarray(arr, dtype=le_dtype)
            field.tensor.dtype = contig.dtype.name
            field.tensor.shape.extend(int(d) for d in contig.shape)
            field.tensor.data = contig.tobytes()
    return msg.SerializeToString(deterministic=True)


def _write_synthetic_tensor_shards(
    root_dir: Path,
    *,
    num_episodes: int = 3,
    steps_per_episode: int = 12,
    image_hw: tuple[int, int] = (32, 32),
    state_dim: int = 6,
    action_dim: int = 6,
    fps: int = 20,
) -> tuple[Path, Path]:
    """Writes a synthetic episodic ``tensor_shards`` dataset with zero Parquet/MP4 files."""
    rng = np.random.default_rng(42)
    h, w = image_hw
    shard_rel = "shards/shard-00000.array_record"
    shard_path = root_dir / shard_rel
    shard_path.parent.mkdir(parents=True, exist_ok=True)

    packed_records: list[bytes] = []
    episodes: list[dict[str, Any]] = []
    train_ep_indices: list[int] = []
    val_ep_indices: list[int] = []

    all_imgs: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []

    global_idx = 0
    for ep_i in range(num_episodes):
        split = "train" if ep_i < max(1, num_episodes - 1) else "val"
        if split == "train":
            train_ep_indices.append(ep_i)
        else:
            val_ep_indices.append(ep_i)
        episodes.append(
            {
                "episode_id": f"ep_{ep_i:03d}",
                "start_idx": global_idx,
                "length": steps_per_episode,
                "split": split,
                "metadata": {"task": "insert_connector"},
            }
        )
        for t in range(steps_per_episode):
            img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
            depth = rng.integers(500, 1500, size=(h, w), dtype=np.uint16)
            state = (rng.normal(scale=0.2, size=(state_dim,)) + float(t) * 0.05).astype(np.float32)
            action = (rng.normal(scale=0.2, size=(action_dim,)) - float(t) * 0.03).astype(np.float32)
            if split == "train":
                all_imgs.append(img)
                all_states.append(state)
                all_actions.append(action)
            packed = _pack_tensor_record(
                {
                    "obs.cam_wrist": img,
                    "obs.depth_wrist": depth,
                    "obs.joint_pos": state,
                    "action": action,
                },
                image_encodings={"obs.cam_wrist": "png", "obs.depth_wrist": "png"},
            )
            packed_records.append(packed)
            global_idx += 1

    writer = ar_mod.ArrayRecordWriter(str(shard_path), "group_size:1")
    for rec in packed_records:
        writer.write(rec)
    writer.close()

    imgs_np = np.stack(all_imgs, axis=0).astype(np.float64)
    states_np = np.stack(all_states, axis=0).astype(np.float64)
    actions_np = np.stack(all_actions, axis=0).astype(np.float64)

    def _vec_stats(arr: np.ndarray) -> dict[str, Any]:
        return {
            "count": int(arr.shape[0]),
            "shape": [int(arr.shape[-1])],
            "mean": arr.mean(axis=0).tolist(),
            "std": np.maximum(arr.std(axis=0), 1e-4).tolist(),
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "q01": np.quantile(arr, 0.01, axis=0).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).tolist(),
        }

    flat_imgs = imgs_np.reshape(-1, 3)
    manifest = {
        "format_name": "tensor_shards",
        "format_version": "1.0",
        "record_encoding": "tensor_record_proto_v1",
        "dataset_name": "synthetic_lerobot_ts",
        "structure": "episodic",
        "total_records": global_idx,
        "schema": {
            "obs.cam_wrist": {
                "dtype": "uint8",
                "shape": [h, w, 3],
                "modality": "image",
                "encoding": "png",
                "layout": "HWC",
            },
            "obs.depth_wrist": {
                "dtype": "uint16",
                "shape": [h, w],
                "modality": "depth",
                "encoding": "png",
                "layout": "HW",
            },
            "obs.joint_pos": {
                "dtype": "float32",
                "shape": [state_dim],
                "modality": "joint_state",
                "encoding": "raw",
            },
            "action": {
                "dtype": "float32",
                "shape": [action_dim],
                "modality": "action",
                "encoding": "raw",
            },
        },
        "shards": [{"file": shard_rel, "num_records": global_idx}],
        "episodes": episodes,
        "splits": {
            "train": {
                "num_records": len(train_ep_indices) * steps_per_episode,
                "episode_indices": train_ep_indices,
            },
            "val": {
                "num_records": len(val_ep_indices) * steps_per_episode,
                "episode_indices": val_ep_indices,
            },
        },
        "stats": {
            "splits_included": ["train"],
            "features": {
                "obs.cam_wrist": {
                    "count": int(flat_imgs.shape[0]),
                    "shape": [3],
                    "mean": flat_imgs.mean(axis=0).tolist(),
                    "std": np.maximum(flat_imgs.std(axis=0), 1e-4).tolist(),
                    "min": flat_imgs.min(axis=0).tolist(),
                    "max": flat_imgs.max(axis=0).tolist(),
                    "q01": np.quantile(flat_imgs, 0.01, axis=0).tolist(),
                    "q99": np.quantile(flat_imgs, 0.99, axis=0).tolist(),
                },
                "obs.joint_pos": _vec_stats(states_np),
                "action": _vec_stats(actions_np),
            },
        },
        "metadata": {"fps": fps, "robot_type": "franka"},
    }
    (root_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    key_mapping = {
        "obs.cam_wrist": "observation.images.wrist",
        "obs.joint_pos": "observation.state",
        "action": "action",
    }
    km_path = root_dir / "key_mapping.json"
    km_path.write_text(json.dumps(key_mapping, indent=2), encoding="utf-8")
    return root_dir, km_path


def test_tensor_record_wire_codec_round_trip_and_key_projection() -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, size=(16, 20, 3), dtype=np.uint8)
    depth = rng.integers(0, 65535, size=(16, 20), dtype=np.uint16)
    vec = rng.normal(size=(7,)).astype(np.float32)

    raw = _pack_tensor_record(
        {"rgb": rgb, "depth": depth, "vec": vec, "note": "cable_regrasp"},
        image_encodings={"rgb": "png", "depth": "png"},
    )
    proto_msg = tensor_record_pb2.TensorRecord()
    proto_msg.ParseFromString(raw)
    assert set(proto_msg.fields.keys()) == {"rgb", "depth", "vec", "note"}
    assert proto_msg.fields["rgb"].WhichOneof("value") == "image"
    assert proto_msg.fields["vec"].WhichOneof("value") == "tensor"
    assert proto_msg.fields["note"].text == "cable_regrasp"

    unpacked = ts_mod.unpack_tensor_record(raw)
    assert np.array_equal(unpacked["rgb"], rgb)
    assert np.array_equal(unpacked["depth"], depth)
    assert np.allclose(unpacked["vec"], vec)
    assert unpacked["note"] == "cable_regrasp"

    projected = ts_mod.unpack_tensor_record(raw, keys={"vec", "note"})
    assert set(projected.keys()) == {"vec", "note"}
    assert np.allclose(projected["vec"], vec)


def test_metadata_windowing_padding_splits_and_pickle_safety(tmp_path: Path) -> None:
    ds_root, km_path = _write_synthetic_tensor_shards(tmp_path / "ts_ds", num_episodes=3, steps_per_episode=8)
    assert is_tensor_shards_root(ds_root)
    assert not is_tensor_shards_root(tmp_path)
    # Zero parquet / mp4 files on disk.
    assert not list(ds_root.rglob("*.parquet"))
    assert not list(ds_root.rglob("*.mp4"))

    key_mapping = json.loads(km_path.read_text(encoding="utf-8"))
    meta = TensorShardsDatasetMetadata("intrinsic/test", ds_root, key_mapping=key_mapping)
    assert meta.fps == 20
    assert meta.camera_keys == ["observation.images.wrist"]
    assert meta.total_episodes == 3
    assert meta.stats["observation.images.wrist"]["mean"].shape == (3, 1, 1)
    assert float(meta.stats["observation.images.wrist"]["max"].max()) <= 1.0 + 1e-6

    ds = TensorShardsLeRobotDataset(
        "intrinsic/test",
        ds_root,
        split="train",
        key_mapping=key_mapping,
        delta_timestamps={
            "observation.images.wrist": [-0.05, 0.0],
            "observation.state": [-0.05, 0.0],
            "action": [0.0, 0.05, 0.10, 0.15],
        },
        return_uint8=True,
    )
    assert ds.num_episodes == 2
    assert len(ds) == 16
    assert ds.absolute_to_relative_idx is not None

    # Step 0 of episode 0 has t-1 padded and t+0..3 valid.
    first = ds[0]
    assert first["observation.images.wrist"].shape == (2, 3, 32, 32)
    assert first["observation.images.wrist"].dtype == torch.uint8
    assert first["observation.state"].shape == (2, 6)
    assert first["action"].shape == (4, 6)
    assert first["observation.state_is_pad"].tolist() == [True, False]
    assert first["action_is_pad"].tolist() == [False, False, False, False]

    # Last step of episode 0 has future action steps padded.
    last_ep0 = ds[7]
    assert last_ep0["action_is_pad"].tolist() == [False, True, True, True]

    # Pickle round-trip (DataLoader `spawn` worker safety).
    reloaded = pickle.loads(pickle.dumps(ds))
    assert reloaded[0]["action"].shape == (4, 6)
    ds.close()
    reloaded.close()


@pytest.mark.parametrize("policy_kind", ["act", "diffusion"])
def test_smoke_train_act_and_diffusion_10_steps_on_tensor_shards(
    tmp_path: Path,
    policy_kind: str,
) -> None:
    """M5B acceptance: trains ACT and Diffusion 10 steps directly on tensor_shards."""
    torch.manual_seed(0)
    ds_root, km_path = _write_synthetic_tensor_shards(
        tmp_path / f"ts_{policy_kind}",
        num_episodes=3,
        steps_per_episode=16,
        image_hw=(64, 64),
        state_dim=6,
        action_dim=6,
    )
    assert not list(ds_root.rglob("*.parquet"))
    assert not list(ds_root.rglob("*.mp4"))

    if policy_kind == "act":
        policy_cfg = ACTConfig(
            chunk_size=4,
            n_action_steps=4,
            vision_backbone="resnet18",
            pretrained_backbone_weights=None,
            dim_model=32,
            dim_feedforward=64,
            n_heads=4,
            n_encoder_layers=1,
            n_decoder_layers=1,
            use_vae=True,
            latent_dim=8,
            device="cpu",
        )
    else:
        policy_cfg = DiffusionConfig(
            n_obs_steps=2,
            horizon=8,
            n_action_steps=4,
            drop_n_last_frames=3,
            vision_backbone="resnet18",
            pretrained_backbone_weights=None,
            spatial_softmax_num_keypoints=8,
            down_dims=(32, 64),
            kernel_size=3,
            n_groups=4,
            diffusion_step_embed_dim=32,
            num_train_timesteps=10,
            num_inference_steps=2,
            do_mask_loss_for_padding=True,
            device="cpu",
        )

    train_cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=f"intrinsic/smoke_{policy_kind}",
            root=str(ds_root),
            key_mapping_path=str(km_path),
            eval_split=0.25,
            use_imagenet_stats=True,
        ),
        policy=policy_cfg,
        output_dir=tmp_path / f"out_{policy_kind}",
        batch_size=4,
        steps=10,
        num_workers=0,
        seed=42,
    )

    train_ds, eval_ds = make_train_eval_datasets(train_cfg)
    assert isinstance(train_ds, TensorShardsLeRobotDataset)
    assert isinstance(eval_ds, TensorShardsLeRobotDataset)
    assert train_ds.num_episodes == 2
    assert eval_ds.num_episodes == 1

    policy = make_policy(cfg=train_cfg.policy, ds_meta=train_ds.meta)
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=train_cfg.policy,
        dataset_stats=train_ds.meta.stats,
    )
    sampler = EpisodeAwareSampler(
        train_ds.meta.episodes["dataset_from_index"],
        train_ds.meta.episodes["dataset_to_index"],
        episode_indices_to_use=train_ds.episodes,
        drop_n_last_frames=getattr(train_cfg.policy, "drop_n_last_frames", 0),
        shuffle=True,
        seed=42,
        absolute_to_relative_idx=train_ds.absolute_to_relative_idx,
    )
    loader = DataLoader(
        train_ds,
        batch_size=4,
        sampler=sampler,
        num_workers=0,
        collate_fn=lerobot_collate_fn,
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    policy.train()

    step = 0
    losses: list[float] = []
    while step < 10:
        for raw_batch in loader:
            if step >= 10:
                break
            batch = _preprocess_dataset_batch(
                raw_batch,
                train_ds.meta.camera_keys,
                rename_map={},
                preprocessor=preprocessor,
            )
            optimizer.zero_grad()
            loss, _ = policy(batch)
            assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss}"
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            step += 1

    assert len(losses) == 10
    assert all(np.isfinite(v) for v in losses)
    train_ds.close()
    eval_ds.close()


def test_make_train_eval_datasets_uses_manifest_eval_split_name(tmp_path: Path) -> None:
    ds_root, km_path = _write_synthetic_tensor_shards(
        tmp_path / "ts_manifest_splits",
        num_episodes=3,
        steps_per_episode=8,
        image_hw=(64, 64),
        state_dim=6,
        action_dim=6,
    )
    policy_cfg = ACTConfig(
        chunk_size=4,
        n_action_steps=4,
        vision_backbone="resnet18",
        pretrained_backbone_weights=None,
        dim_model=32,
        dim_feedforward=64,
        n_heads=4,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=True,
        latent_dim=8,
        push_to_hub=False,
        device="cpu",
    )

    # Mutual exclusivity between eval_split and eval_split_name.
    with pytest.raises(ValueError, match="Cannot set both dataset.eval_split_name and dataset.eval_split"):
        DatasetConfig(
            repo_id="intrinsic/test",
            root=str(ds_root),
            eval_split=0.2,
            eval_split_name="val",
        )

    # Disjoint episode-level splits loaded directly from manifest.json.
    train_cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="intrinsic/test_manifest_eval",
            root=str(ds_root),
            key_mapping_path=str(km_path),
            split="train",
            eval_split_name="val",
            use_imagenet_stats=True,
        ),
        policy=policy_cfg,
        output_dir=tmp_path / "out_manifest_eval",
        batch_size=4,
        steps=10,
        eval_steps=5,
        num_workers=0,
        seed=42,
    )
    train_cfg.validate()
    train_ds, eval_ds = make_train_eval_datasets(train_cfg)
    assert isinstance(train_ds, TensorShardsLeRobotDataset)
    assert isinstance(eval_ds, TensorShardsLeRobotDataset)
    assert train_ds.episodes == [0, 1]
    assert eval_ds.episodes == [2]
    assert set(train_ds.episodes).isdisjoint(set(eval_ds.episodes))

    # Open-loop eval pass uses prior (z=0) with no KL term.
    policy = make_policy(cfg=train_cfg.policy, ds_meta=train_ds.meta)
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=train_cfg.policy,
        dataset_stats=train_ds.meta.stats,
    )
    eval_loader = DataLoader(eval_ds, batch_size=4, shuffle=False, num_workers=0)
    policy.eval()
    with torch.no_grad():
        raw_batch = next(iter(eval_loader))
        eval_batch = _preprocess_dataset_batch(
            raw_batch, train_ds.meta.camera_keys, rename_map={}, preprocessor=preprocessor
        )
        eval_loss, loss_dict = policy(eval_batch)
    assert torch.isfinite(eval_loss)
    assert "l1_loss" in loss_dict
    assert "kld_loss" not in loss_dict

    train_ds.close()
    eval_ds.close()

    # Forgetting dataset.split causes train to include val episodes -> rejected.
    overlap_cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="intrinsic/test_overlap",
            root=str(ds_root),
            key_mapping_path=str(km_path),
            split=None,
            eval_split_name="val",
        ),
        policy=policy_cfg,
        output_dir=tmp_path / "out_overlap",
        batch_size=4,
        steps=10,
        eval_steps=5,
        num_workers=0,
    )
    with pytest.raises(ValueError, match="Training episodes overlap with eval_split_name"):
        make_train_eval_datasets(overlap_cfg)

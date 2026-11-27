#!/usr/bin/env python

"""Read-only PyTorch Dataset adapter for Intrinsic ``tensor_shards`` in LeRobot."""

from __future__ import annotations

import bisect
import collections
import io
import itertools
import json
import math
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from google.protobuf import message as proto_message
from PIL import Image

from . import tensor_record_pb2
from .feature_utils import check_delta_timestamps, get_delta_indices
from .utils import resolve_episode_indices

MANIFEST_FILENAME = "manifest.json"
TENSOR_SHARDS_FORMAT = "tensor_shards"
DEFAULT_MAX_OPEN_SHARDS = 64


def _decode_field(key: str, field: tensor_record_pb2.TensorRecord.Field) -> Any:
    kind = field.WhichOneof("value")
    if kind == "tensor":
        tensor = field.tensor
        if not tensor.dtype:
            raise ValueError(f"Corrupt TensorRecord tensor for {key!r}: empty dtype.")
        base_dtype = np.dtype(tensor.dtype)
        if base_dtype.hasobject:
            raise ValueError(f"Refusing to decode object-dtype tensor for {key!r}.")
        shape = tuple(int(dim) for dim in tensor.shape)
        if any(dim < 0 for dim in shape):
            raise ValueError(f"Invalid dimension in tensor shape {shape!r} for {key!r}.")
        le_dtype = base_dtype.newbyteorder("<") if base_dtype.itemsize > 1 else base_dtype
        expected_nbytes = math.prod(shape) * le_dtype.itemsize
        if len(tensor.data) != expected_nbytes:
            raise ValueError(
                f"Corrupt tensor byte length for {key!r}: got {len(tensor.data)}, "
                f"expected {expected_nbytes} for shape={shape}, dtype={base_dtype}."
            )
        return (
            np.frombuffer(tensor.data, dtype=le_dtype)
            .reshape(shape)
            .astype(np.dtype(base_dtype.name), copy=True)
        )

    if kind == "image":
        img = field.image
        if not img.data:
            raise ValueError(f"Corrupt TensorRecord image for {key!r}: empty bytes.")
        with Image.open(io.BytesIO(img.data)) as pil_img:
            arr = np.asarray(pil_img)
        dtype_str = img.dtype or "uint8"
        if dtype_str == "uint16":
            arr = arr.astype(np.uint16, copy=False)
        elif dtype_str == "uint8":
            arr = arr.astype(np.uint8, copy=False)
        shape = tuple(int(dim) for dim in img.shape)
        if len(shape) == 3 and shape[2] == 1 and arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
        if shape and tuple(arr.shape) != shape:
            raise ValueError(
                f"Decoded image shape {tuple(arr.shape)} for {key!r} does not match header shape {shape}."
            )
        return np.ascontiguousarray(arr).copy()

    if kind == "text":
        return field.text

    raise ValueError(f"Corrupt TensorRecord field {key!r}: value oneof is unset.")


def unpack_tensor_record(
    data: bytes | bytearray | memoryview,
    *,
    keys: Collection[str] | None = None,
) -> dict[str, Any]:
    """Unpacks a ``TensorRecord`` protobuf message, decoding only requested ``keys``."""
    raw = data.tobytes() if isinstance(data, memoryview) else bytes(data)
    record_proto = tensor_record_pb2.TensorRecord()
    try:
        record_proto.ParseFromString(raw)
    except proto_message.DecodeError as err:
        raise ValueError(f"Corrupt TensorRecord protobuf payload: {err}") from err

    wanted = frozenset(keys) if keys is not None else None
    result: dict[str, Any] = {}
    for key, field in record_proto.fields.items():
        if not key:
            raise ValueError("Corrupt TensorRecord: empty feature key.")
        if wanted is not None and key not in wanted:
            continue
        result[key] = _decode_field(key, field)
    return result


def is_tensor_shards_root(root: str | Path | None) -> bool:
    """Returns True when ``root`` is a local directory containing a ``tensor_shards`` manifest."""
    if root is None or "://" in str(root):
        return False
    manifest_path = Path(root) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return False
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return isinstance(raw, dict) and raw.get("format_name") == TENSOR_SHARDS_FORMAT
    except (OSError, ValueError):
        return False


def _open_array_record_reader(path: str) -> Any:
    try:
        from array_record.python import array_record_module  # noqa: PLC0415
    except ImportError as err:
        raise ImportError(
            "Reading `tensor_shards` `.array_record` files requires the `array-record` package "
            "(`pip install array-record`)."
        ) from err
    return array_record_module.ArrayRecordReader(path)


def _convert_feature_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    modality = str(spec.get("modality", "tensor")).lower()
    raw_shape = tuple(int(d) if d is not None else -1 for d in spec.get("shape", ()))
    if modality in ("image", "depth"):
        shape = (raw_shape[0], raw_shape[1], 1) if len(raw_shape) == 2 else raw_shape
        out: dict[str, Any] = {
            "dtype": "image",
            "shape": shape,
            "names": ["height", "width", "channels"],
        }
        if modality == "depth":
            out["info"] = {"is_depth_map": True}
        return out
    return {
        "dtype": str(spec.get("dtype", "float32")),
        "shape": raw_shape if raw_shape else (1,),
        "names": list(spec.get("names") or []) or None,
    }


def _convert_feature_stats(
    raw_stats: Mapping[str, Any],
    *,
    is_image: bool,
    src_dtype: str,
) -> dict[str, np.ndarray]:
    shape = tuple(int(d) for d in raw_stats.get("shape", ()))
    scale = 255.0 if (is_image and src_dtype == "uint8" and max(raw_stats.get("max", (0.0,))) > 1.0) else 1.0
    out: dict[str, np.ndarray] = {}
    for stat_name in ("mean", "std", "min", "max", "q01", "q99"):
        if stat_name not in raw_stats:
            continue
        arr = np.asarray(raw_stats[stat_name], dtype=np.float32) / scale
        out[stat_name] = arr.reshape((arr.size, 1, 1)) if is_image else (arr.reshape(shape) if shape else arr)
    if "count" in raw_stats:
        out["count"] = np.asarray([int(raw_stats["count"])], dtype=np.int64)
    return out


class TensorShardsDatasetMetadata:
    """LeRobot-compatible metadata wrapper over a ``tensor_shards`` ``manifest.json``."""

    has_language_columns: bool = False

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        *,
        key_mapping: Mapping[str, str] | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.root = Path(root).resolve()
        manifest_path = self.root / MANIFEST_FILENAME
        with manifest_path.open("r", encoding="utf-8") as handle:
            self.manifest: dict[str, Any] = json.load(handle)

        if self.manifest.get("format_name") != TENSOR_SHARDS_FORMAT:
            raise ValueError(
                f"Expected format_name={TENSOR_SHARDS_FORMAT!r}, got {self.manifest.get('format_name')!r}."
            )

        meta_dict = self.manifest.get("metadata") or {}
        raw_fps = meta_dict.get("fps", 30)
        self.fps: int | float = int(raw_fps) if float(raw_fps).is_integer() else float(raw_fps)

        manifest_schema: dict[str, dict[str, Any]] = self.manifest.get("schema") or {}
        if key_mapping:
            for src_key in key_mapping:
                if src_key not in manifest_schema:
                    raise KeyError(
                        f"key_mapping source key {src_key!r} not found in manifest.schema "
                        f"({sorted(manifest_schema)})."
                    )
            self.key_mapping: dict[str, str] = dict(key_mapping)
        else:
            self.key_mapping = {k: k for k in manifest_schema}
        self.reverse_key_mapping: dict[str, str] = {dst: src for src, dst in self.key_mapping.items()}

        features: dict[str, dict[str, Any]] = {
            dst_key: _convert_feature_spec(manifest_schema[src_key])
            for src_key, dst_key in self.key_mapping.items()
        }
        features.setdefault("timestamp", {"dtype": "float32", "shape": (1,), "names": None})
        features.setdefault("frame_index", {"dtype": "int64", "shape": (1,), "names": None})
        features.setdefault("episode_index", {"dtype": "int64", "shape": (1,), "names": None})
        features.setdefault("index", {"dtype": "int64", "shape": (1,), "names": None})
        features.setdefault("task_index", {"dtype": "int64", "shape": (1,), "names": None})
        self.features = features

        self.camera_keys: list[str] = [k for k, ft in features.items() if ft["dtype"] in ("image", "video")]
        self.depth_keys: list[str] = [
            k for k, ft in features.items() if (ft.get("info") or {}).get("is_depth_map", False)
        ]

        raw_stats = (self.manifest.get("stats") or {}).get("features") or {}
        self.stats: dict[str, dict[str, Any]] = {
            dst_key: _convert_feature_stats(
                raw_stats[src_key],
                is_image=str(manifest_schema[src_key].get("modality", "")).lower() == "image",
                src_dtype=str(manifest_schema[src_key].get("dtype", "float32")),
            )
            for src_key, dst_key in self.key_mapping.items()
            if src_key in raw_stats
        }

        raw_episodes = self.manifest.get("episodes") or []
        default_task = str(meta_dict.get("task", self.manifest.get("dataset_name") or repo_id))
        if raw_episodes:
            ep_rows = [
                {
                    "episode_index": ep_idx,
                    "dataset_from_index": int(ep["start_idx"]),
                    "dataset_to_index": int(ep["start_idx"]) + int(ep["length"]),
                    "length": int(ep["length"]),
                    "split": str(ep.get("split", "train")),
                    "tasks": [str((ep.get("metadata") or {}).get("task", default_task))],
                }
                for ep_idx, ep in enumerate(raw_episodes)
            ]
        else:
            total = int(self.manifest.get("total_records", 0))
            ep_rows = (
                [
                    {
                        "episode_index": 0,
                        "dataset_from_index": 0,
                        "dataset_to_index": total,
                        "length": total,
                        "split": "train",
                        "tasks": [default_task],
                    }
                ]
                if total > 0
                else []
            )

        self._episode_rows = ep_rows
        self.episodes: dict[str, list[Any]] = {
            col: [row[col] for row in ep_rows]
            for col in ("episode_index", "dataset_from_index", "dataset_to_index", "length", "tasks")
        }
        self.total_episodes = len(ep_rows)
        task_list = sorted({row["tasks"][0] for row in ep_rows}) if ep_rows else [default_task]
        self._task_to_idx: dict[str, int] = {t: i for i, t in enumerate(task_list)}

    def resolve_split_episodes(self, split: str) -> list[int]:
        splits = self.manifest.get("splits") or {}
        if split in splits and splits[split].get("episode_indices"):
            return [int(i) for i in splits[split]["episode_indices"]]
        matched = [row["episode_index"] for row in self._episode_rows if row["split"] == split]
        if not matched:
            raise KeyError(f"Split {split!r} not found in manifest episodes/splits.")
        return matched


class TensorShardsLeRobotDataset(torch.utils.data.Dataset):
    """Map-style PyTorch Dataset serving ``tensor_shards`` directly to LeRobot policies."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        *,
        episodes: list[int] | None = None,
        split: str | None = None,
        key_mapping: Mapping[str, str] | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        image_transforms: Callable | None = None,
        tolerance_s: float = 1e-4,
        return_uint8: bool = False,
        max_open_shards: int = DEFAULT_MAX_OPEN_SHARDS,
    ) -> None:
        self.repo_id = repo_id
        self.root = Path(root).resolve()
        self.meta = TensorShardsDatasetMetadata(repo_id, self.root, key_mapping=key_mapping)
        self._return_uint8 = return_uint8
        self._image_transforms = image_transforms
        self._max_open_shards = max(1, int(max_open_shards))

        if episodes is None and split is not None:
            episodes = self.meta.resolve_split_episodes(split)
        self.episodes: list[int] | None = resolve_episode_indices(episodes, self.meta.total_episodes)

        self.delta_indices: dict[str, list[int]] | None = None
        if delta_timestamps is not None:
            check_delta_timestamps(delta_timestamps, self.meta.fps, tolerance_s)
            self.delta_indices = get_delta_indices(delta_timestamps, self.meta.fps)

        raw_shards = [s for s in (self.meta.manifest.get("shards") or []) if int(s["num_records"]) > 0]
        self._shard_ends: tuple[int, ...] = tuple(itertools.accumulate(int(s["num_records"]) for s in raw_shards))
        self._shard_paths: tuple[str, ...] = tuple(str((self.root / s["file"]).resolve()) for s in raw_shards)

        selected_eps = (
            self.episodes if self.episodes is not None else list(range(self.meta.total_episodes))
        )
        self._index_table: list[tuple[int, int, int]] = [
            (ep["dataset_from_index"] + offset, ep_idx, offset)
            for ep_idx in selected_eps
            for ep in (self.meta._episode_rows[ep_idx],)
            for offset in range(ep["length"])
        ]
        self.num_frames = len(self._index_table)
        self.num_episodes = len(selected_eps)
        self.absolute_to_relative_idx: dict[int, int] | None = (
            {abs_idx: rel_idx for rel_idx, (abs_idx, _, _) in enumerate(self._index_table)}
            if self.episodes is not None
            else None
        )

        self._pid: int = os.getpid()
        self._readers: collections.OrderedDict[int, Any] = collections.OrderedDict()

    def __len__(self) -> int:
        return self.num_frames

    def _get_shard_reader(self, shard_idx: int) -> Any:
        current_pid = os.getpid()
        if current_pid != self._pid:
            self._readers.clear()
            self._pid = current_pid
        reader = self._readers.get(shard_idx)
        if reader is not None:
            self._readers.move_to_end(shard_idx)
            return reader
        while len(self._readers) >= self._max_open_shards:
            _, evicted = self._readers.popitem(last=False)
            if hasattr(evicted, "close"):
                evicted.close()
        reader = _open_array_record_reader(self._shard_paths[shard_idx])
        self._readers[shard_idx] = reader
        return reader

    def _read_records(self, indices: Sequence[int], keys: Collection[str]) -> dict[int, dict[str, Any]]:
        grouped: dict[int, list[tuple[int, int]]] = {}
        for abs_idx in sorted(set(indices)):
            shard_idx = bisect.bisect_right(self._shard_ends, abs_idx)
            shard_start = self._shard_ends[shard_idx - 1] if shard_idx > 0 else 0
            grouped.setdefault(shard_idx, []).append((abs_idx, abs_idx - shard_start))

        out: dict[int, dict[str, Any]] = {}
        for shard_idx, entries in grouped.items():
            raw_list = self._get_shard_reader(shard_idx).read([local_idx for _, local_idx in entries])
            for (abs_idx, _), raw_bytes in zip(entries, raw_list, strict=True):
                out[abs_idx] = unpack_tensor_record(raw_bytes, keys=keys)
        return out

    def _to_lerobot_tensor(self, dst_key: str, value: Any) -> Any:
        if isinstance(value, str):
            return value
        arr = np.asarray(value)
        if dst_key in self.meta.camera_keys:
            if arr.ndim == 2:
                arr = arr[:, :, np.newaxis]
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
            if dst_key in self.meta.depth_keys:
                return tensor.float()
            return tensor.to(dtype=torch.uint8) if self._return_uint8 else tensor.to(dtype=torch.float32) / 255.0
        return torch.from_numpy(arr if arr.ndim == 0 else np.ascontiguousarray(arr))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        abs_idx, ep_idx, frame_idx = self._index_table[idx]
        ep = self.meta._episode_rows[ep_idx]
        ep_start = ep["dataset_from_index"]
        ep_end = ep["dataset_to_index"]

        keys_by_abs_idx: dict[int, set[str]] = collections.defaultdict(set)
        window_indices: dict[str, list[int]] = {}
        padding_masks: dict[str, torch.Tensor] = {}

        for dst_key, src_key in self.meta.reverse_key_mapping.items():
            if self.delta_indices is not None and dst_key in self.delta_indices:
                deltas = self.delta_indices[dst_key]
                clamped = [max(ep_start, min(ep_end - 1, abs_idx + d)) for d in deltas]
                window_indices[dst_key] = clamped
                padding_masks[f"{dst_key}_is_pad"] = torch.BoolTensor(
                    [(abs_idx + d < ep_start) or (abs_idx + d >= ep_end) for d in deltas]
                )
                for q_idx in clamped:
                    keys_by_abs_idx[q_idx].add(src_key)
            else:
                keys_by_abs_idx[abs_idx].add(src_key)

        keyset_to_indices: dict[frozenset[str], list[int]] = collections.defaultdict(list)
        for q_idx, kset in keys_by_abs_idx.items():
            keyset_to_indices[frozenset(kset)].append(q_idx)

        fetched: dict[int, dict[str, Any]] = {}
        for kset, q_list in keyset_to_indices.items():
            fetched.update(self._read_records(q_list, keys=kset))

        item: dict[str, Any] = {}
        for dst_key, src_key in self.meta.reverse_key_mapping.items():
            if dst_key in window_indices:
                item[dst_key] = torch.stack(
                    [self._to_lerobot_tensor(dst_key, fetched[q_idx][src_key]) for q_idx in window_indices[dst_key]],
                    dim=0,
                )
            else:
                item[dst_key] = self._to_lerobot_tensor(dst_key, fetched[abs_idx][src_key])

        item.update(padding_masks)

        if self._image_transforms is not None:
            for cam in self.meta.camera_keys:
                if cam in self.meta.depth_keys or cam not in item:
                    continue
                img_t = item[cam]
                item[cam] = (
                    torch.stack([self._image_transforms(f) for f in img_t], dim=0)
                    if img_t.ndim == 4
                    else self._image_transforms(img_t)
                )

        task_name = item["task"] if isinstance(item.get("task"), str) else ep["tasks"][0]
        item["episode_index"] = torch.tensor(ep_idx, dtype=torch.int64)
        item["frame_index"] = torch.tensor(frame_idx, dtype=torch.int64)
        item["index"] = torch.tensor(abs_idx, dtype=torch.int64)
        if "timestamp" in item and isinstance(item["timestamp"], torch.Tensor):
            item["timestamp"] = item["timestamp"].to(dtype=torch.float32)
        else:
            item["timestamp"] = torch.tensor(float(frame_idx) / float(self.meta.fps), dtype=torch.float32)
        item["task_index"] = torch.tensor(self.meta._task_to_idx.get(task_name, 0), dtype=torch.int64)
        item["task"] = task_name
        return item

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_readers"] = collections.OrderedDict()
        state["_pid"] = -1
        return state

    def close(self) -> None:
        if os.getpid() == self._pid:
            for reader in self._readers.values():
                if hasattr(reader, "close"):
                    reader.close()
        self._readers.clear()

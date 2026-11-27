#!/usr/bin/env python

"""Compare ``LeRobotDataset`` and ``TensorShardsLeRobotDataset`` without shuffling."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.datasets import (
    EpisodeAwareSampler,
    LeRobotDataset,
    TensorShardsDatasetMetadata,
    TensorShardsLeRobotDataset,
)
from lerobot.utils.collate import lerobot_collate_fn

_ALIASES: dict[str, tuple[str, ...]] = {
    "obs.base_t_tip_pose": ("observation.state",),
    "obs.state": ("observation.state",),
    "obs.qpos": ("observation.joint_position", "observation.state"),
    "obs.qvel": ("observation.joint_velocity",),
    "obs.twist": ("observation.twist",),
    "obs.wrench": ("observation.wrench",),
    "reward": ("next.reward",),
    "done": ("next.done",),
}


def _resolve_key_mapping(arg: str | None, le_root: Path, ts_root: Path) -> dict[str, str]:
    if arg is not None:
        p = Path(arg)
        raw = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(arg)
        return {str(k): str(v) for k, v in raw.items()}

    le_feats = json.loads((le_root / "meta" / "info.json").read_text(encoding="utf-8")).get("features") or {}
    ts_schema = json.loads((ts_root / "manifest.json").read_text(encoding="utf-8")).get("schema") or {}
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for src, spec in ts_schema.items():
        candidates: tuple[str, ...]
        if src in le_feats or src == "task":
            candidates = (src,)
        elif str(spec.get("modality", "")).lower() in ("image", "depth") and src.startswith("obs."):
            candidates = (f"observation.images.{src.removeprefix('obs.')}",)
        elif src in _ALIASES:
            candidates = _ALIASES[src]
        elif src.startswith("obs."):
            candidates = (f"observation.{src.removeprefix('obs.')}",)
        else:
            candidates = ()
        for dst in candidates:
            if (dst in le_feats or dst == "task") and dst not in used:
                mapping[src] = dst
                used.add(dst)
                break
    return mapping


def _delta_timestamps(mode: str, fps: int | float, cameras: list[str]) -> dict[str, list[float]] | None:
    if mode == "none":
        return None
    dt = 1.0 / float(fps)
    if mode == "act":
        return {"action": [i * dt for i in range(4)]}
    return {
        "observation.state": [-dt, 0.0],
        "action": [i * dt for i in range(-1, 7)],
        **{cam: [-dt, 0.0] for cam in cameras},
    }


def _make_loader(ds: LeRobotDataset | TensorShardsLeRobotDataset, batch_size: int) -> DataLoader:
    sampler = EpisodeAwareSampler(
        ds.meta.episodes["dataset_from_index"],
        ds.meta.episodes["dataset_to_index"],
        episode_indices_to_use=ds.episodes,
        shuffle=False,
        absolute_to_relative_idx=ds.absolute_to_relative_idx,
    )
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, collate_fn=lerobot_collate_fn)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lerobot-root", type=Path, required=True)
    parser.add_argument("--tensor-shards-root", type=Path, required=True)
    parser.add_argument("--key-mapping", type=str, default=None)
    parser.add_argument("--episodes", type=str, default=None)
    parser.add_argument("--delta-mode", choices=("none", "act", "diffusion"), default="none")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=5, help="0 compares the entire dataset.")
    parser.add_argument("--tolerance-s", type=float, default=0.05)
    parser.add_argument("--return-uint8", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--float-atol", type=float, default=1e-5)
    parser.add_argument("--image-mae-tol", type=float, default=5.0)
    args = parser.parse_args()

    le_root = args.lerobot_root.expanduser().resolve()
    ts_root = args.tensor_shards_root.expanduser().resolve()
    episodes = [int(x) for x in args.episodes.split(",") if x.strip()] if args.episodes else None
    key_mapping = _resolve_key_mapping(args.key_mapping, le_root, ts_root)

    ts_meta = TensorShardsDatasetMetadata("local/tensor_shards", ts_root, key_mapping=key_mapping)
    deltas = _delta_timestamps(args.delta_mode, ts_meta.fps, ts_meta.camera_keys)

    le_ds = LeRobotDataset(
        "local/lerobot", root=le_root, episodes=episodes, delta_timestamps=deltas,
        tolerance_s=args.tolerance_s, return_uint8=args.return_uint8,
    )
    ts_ds = TensorShardsLeRobotDataset(
        "local/tensor_shards", ts_root, episodes=episodes, key_mapping=key_mapping,
        delta_timestamps=deltas, tolerance_s=args.tolerance_s, return_uint8=args.return_uint8,
    )

    errors: list[str] = []
    for name, a, b in (
        ("num_frames", len(le_ds), len(ts_ds)),
        ("num_episodes", le_ds.num_episodes, ts_ds.num_episodes),
        ("fps", le_ds.fps, ts_ds.meta.fps),
        ("episodes.length", list(le_ds.meta.episodes["length"]), list(ts_ds.meta.episodes["length"])),
        ("episodes.from_index", list(le_ds.meta.episodes["dataset_from_index"]), list(ts_ds.meta.episodes["dataset_from_index"])),
        ("episodes.tasks", list(le_ds.meta.episodes["tasks"]), list(ts_ds.meta.episodes["tasks"])),
    ):
        if a != b:
            errors.append(f"metadata.{name} mismatch")
        print(f"[{'OK' if a == b else 'MISMATCH'}] metadata.{name}")

    for k in sorted((set(le_ds.meta.stats or {}) & set(ts_ds.meta.stats or {})) - set(ts_ds.meta.camera_keys)):
        diff = max(
            float(np.abs(np.asarray(le_ds.meta.stats[k][s], float).reshape(-1) - np.asarray(ts_ds.meta.stats[k][s], float).reshape(-1)).max())
            for s in ("mean", "std", "min", "max")
            if s in le_ds.meta.stats[k] and s in ts_ds.meta.stats[k]
        )
        ok = diff <= max(args.float_atol, 1e-4)
        if not ok:
            errors.append(f"stats.{k} max_abs_diff={diff:.3e}")
        print(f"[{'OK' if ok else 'MISMATCH'}] stats.{k}: max_abs_diff={diff:.3e}")

    cam_keys = set(ts_ds.meta.camera_keys)
    img_tol = args.image_mae_tol if args.return_uint8 else args.image_mae_tol / 255.0
    summary: dict[str, dict[str, Any]] = {}
    only_le: set[str] = set()
    only_ts: set[str] = set()

    for b_idx, (le_b, ts_b) in enumerate(zip(_make_loader(le_ds, args.batch_size), _make_loader(ts_ds, args.batch_size), strict=True)):
        if args.max_batches > 0 and b_idx >= args.max_batches:
            break
        only_le |= set(le_b) - set(ts_b)
        only_ts |= set(ts_b) - set(le_b)
        for k in sorted(set(le_b) & set(ts_b)):
            vl, vt = le_b[k], ts_b[k]
            rec = summary.setdefault(k, {"max": 0.0, "mae": 0.0, "mse": 0.0, "n": 0, "bad": 0})
            rec["n"] += 1
            if isinstance(vl, torch.Tensor) and isinstance(vt, torch.Tensor):
                if vl.shape != vt.shape or vl.dtype != vt.dtype:
                    rec["bad"] += 1
                    errors.append(f"batch[{b_idx}].{k}: ({tuple(vl.shape)},{vl.dtype}) vs ({tuple(vt.shape)},{vt.dtype})")
                elif k in cam_keys:
                    d = (vl.float() - vt.float()).abs()
                    mae = float(d.mean())
                    rec["mae"] += mae
                    rec["mse"] += float((d * d).mean())
                    rec["max"] = max(rec["max"], float(d.max()))
                    if mae > img_tol:
                        rec["bad"] += 1
                        errors.append(f"batch[{b_idx}].{k}: MAE={mae:.3f} > {img_tol:.3f}")
                elif vl.is_floating_point():
                    md = float((vl - vt).abs().max())
                    rec["max"] = max(rec["max"], md)
                    if md > args.float_atol:
                        rec["bad"] += 1
                        errors.append(f"batch[{b_idx}].{k}: max_abs_diff={md:.3e}")
                elif not torch.equal(vl, vt):
                    rec["bad"] += 1
                    errors.append(f"batch[{b_idx}].{k}: exact mismatch")
            elif vl != vt:
                rec["bad"] += 1
                errors.append(f"batch[{b_idx}].{k}: {vl!r} != {vt!r}")

    ts_ds.close()
    if only_le:
        print(f"[INFO] Only in LeRobotDataset: {sorted(only_le)}")
    if only_ts:
        print(f"[INFO] Only in TensorShardsLeRobotDataset: {sorted(only_ts)}")
    for k, rec in sorted(summary.items()):
        tag = "OK" if rec["bad"] == 0 else "MISMATCH"
        if k in cam_keys:
            mae = rec["mae"] / rec["n"]
            mse = rec["mse"] / rec["n"]
            peak = 255.0 if args.return_uint8 else 1.0
            psnr = 10.0 * math.log10((peak * peak) / mse) if mse > 0 else float("inf")
            print(f"[{tag}] {k}: MAE={mae:.3f} PSNR={psnr:.2f}dB max={rec['max']:.1f}")
        else:
            print(f"[{tag}] {k}: max_abs_diff={rec['max']:.3e}")

    if errors:
        print(f"\nFAILED ({len(errors)}): " + "; ".join(errors[:5]))
        return 1
    print("\nALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

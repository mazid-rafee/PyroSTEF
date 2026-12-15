"""FirePred normalization statistics, fitted on training windows only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pyrostef.channels import CROP_SIZE, FP_BAND_IDX
from pyrostef.data.raster import center_crop, load_firepred_on_viirs, read_viirs_ref


def normalize_firepred(fp: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    m = mean.reshape(-1, 1, 1)
    s = np.maximum(std, 0.1).reshape(-1, 1, 1)
    out = np.clip((fp - m) / s, -5.0, 5.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def unique_history_days(rows: Sequence[dict], fires: dict, ts: int) -> list[tuple[str, str]]:
    """Unique (fire_dir, day_path) pairs that appear in the input history of ``rows``."""
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for row in rows:
        fire = fires[row["fire_id"]]
        L = int(row["label_idx"])
        if L < ts:
            continue
        for day_path in fire["day_files"][L - ts : L]:
            key = (fire["fire_dir"], day_path)
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out


def compute_fp_stats(
    train_rows: Sequence[dict], fires: dict, ts: int = 6, verbose: bool = True
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Per-band mean/std of aligned, center-cropped FirePred over unique training days."""
    n_ch = len(FP_BAND_IDX)
    sums = np.zeros(n_ch, dtype=np.float64)
    sqsums = np.zeros(n_ch, dtype=np.float64)
    count = 0
    n_days = n_missing = 0
    days = unique_history_days(train_rows, fires, ts)
    for i, (fire_dir, day_path) in enumerate(days):
        viirs_ref = read_viirs_ref(day_path)
        fp = None
        if viirs_ref.height >= CROP_SIZE and viirs_ref.width >= CROP_SIZE:
            fp = load_firepred_on_viirs(fire_dir, day_path, viirs_ref)
        if fp is None:
            n_missing += 1
        else:
            crop = center_crop(fp, CROP_SIZE, viirs_ref.height, viirs_ref.width)
            sums += crop.sum(axis=(1, 2), dtype=np.float32)
            sqsums += (crop.astype(np.float64) ** 2).sum(axis=(1, 2))
            count += crop.shape[1] * crop.shape[2]
            n_days += 1
        if verbose and ((i + 1) % 25 == 0 or i + 1 == len(days)):
            print(f"\r  FirePred stats: {i + 1}/{len(days)} days | ok={n_days}", end="", flush=True)
    if verbose:
        print()
    mean = (sums / max(count, 1)).astype(np.float32)
    var = sqsums / max(count, 1) - mean.astype(np.float64) ** 2
    std = np.sqrt(np.maximum(var, 1e-6)).astype(np.float32)
    meta = {
        "ts_history": ts,
        "n_day_crops": n_days,
        "n_missing_firepred_days": n_missing,
        "n_train_fires": len({r["fire_id"] for r in train_rows}),
        "n_train_windows": len(train_rows),
    }
    return mean, std, meta


def save_fp_stats(path: Path, mean: np.ndarray, std: np.ndarray, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=mean.astype(np.float32), std=std.astype(np.float32))
    path.with_suffix(".json").write_text(
        json.dumps({"mean": mean.tolist(), "std": std.tolist(), "meta": meta}, indent=2),
        encoding="utf-8",
    )
    return path


def load_fp_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    st = np.load(path, allow_pickle=True)
    return st["mean"].astype(np.float32), st["std"].astype(np.float32)

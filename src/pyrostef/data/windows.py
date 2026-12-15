"""Window construction and the in-memory training dataset.

For a window with label index L over a fire's ordered observation days:
  inputs = days[L - T : L], target = clip(BA[L] - BA[L - 1], 0, 1)
The BA channel of each input frame is that frame's own BA mask.
"""

from __future__ import annotations

import random
import time
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from pyrostef.channels import CROP_SIZE, FP_BAND_IDX
from pyrostef.data.augment import apply_geometric_aug
from pyrostef.data.normalize import normalize_firepred
from pyrostef.data.raster import center_crop, load_ba_mask, load_firepred_on_viirs, load_viirs


def build_input(fire: dict, row: dict, ts: int, fp_mean: np.ndarray, fp_std: np.ndarray) -> np.ndarray:
    """Input tensor (27, T, 256, 256) for one window."""
    days = fire["day_files"]
    L = int(row["label_idx"])
    if L < ts:
        raise RuntimeError(f"T={ts} needs more history for {row['target_key']}")
    frames = []
    for day in days[L - ts : L]:
        sat, ref = load_viirs(fire["fire_dir"], day)
        H, W = ref.height, ref.width
        if H < CROP_SIZE or W < CROP_SIZE:
            raise RuntimeError(f"grid {H}x{W} smaller than crop for {row['target_key']}")
        fp = load_firepred_on_viirs(fire["fire_dir"], day, ref)
        if fp is None:
            fp_crop = np.zeros((len(FP_BAND_IDX), CROP_SIZE, CROP_SIZE), dtype=np.float32)
        else:
            fp_crop = center_crop(normalize_firepred(fp, fp_mean, fp_std), CROP_SIZE, H, W)
        ba = load_ba_mask(day)
        if ba is None:
            ba_crop = np.zeros((1, CROP_SIZE, CROP_SIZE), dtype=np.float32)
        else:
            ba_crop = center_crop(ba, CROP_SIZE, H, W)[np.newaxis]
        frames.append(np.concatenate([center_crop(sat, CROP_SIZE, H, W), fp_crop, ba_crop], axis=0))
    return np.stack(frames, axis=1).astype(np.float32)


def build_label(fire: dict, row: dict) -> np.ndarray:
    """Progression target (256, 256): pixels newly burned between L-1 and L."""
    days = fire["day_files"]
    L = int(row["label_idx"])
    ba_last = load_ba_mask(days[L - 1])
    ba_next = load_ba_mask(days[L])
    if ba_last is None or ba_next is None:
        raise RuntimeError(f"BA mask missing for {row['target_key']}")
    H, W = ba_last.shape
    return center_crop(np.clip(ba_next - ba_last, 0, 1), CROP_SIZE, H, W).astype(np.float32)


def preload_windows(
    rows: Sequence[dict],
    fires: dict,
    ts: int,
    fp_mean: np.ndarray,
    fp_std: np.ndarray,
    split_name: str = "",
    verbose: bool = True,
) -> list[dict]:
    """Build all windows once and keep them in RAM as float16."""
    windows: list[dict] = []
    t0 = time.time()
    for i, row in enumerate(rows):
        fire = fires[row["fire_id"]]
        windows.append(
            {
                "x": build_input(fire, row, ts, fp_mean, fp_std).astype(np.float16),
                "y": build_label(fire, row).astype(np.float16),
                "fire_id": row["fire_id"],
                "target_key": row["target_key"],
            }
        )
        if verbose and ((i + 1) % 25 == 0 or i + 1 == len(rows)):
            mb = sum(w["x"].nbytes + w["y"].nbytes for w in windows) / 1e6
            print(f"\r  preload {split_name} T={ts}: {i + 1}/{len(rows)} | {mb:.0f} MB", end="", flush=True)
    if verbose:
        print(f"\n  preload {split_name} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return windows


class WindowDataset(Dataset):
    """Returns (x, y, fire_id). Masked channels are set to 0 after augmentation."""

    def __init__(
        self,
        windows: Sequence[dict],
        augment: bool = False,
        fp_mean: Optional[np.ndarray] = None,
        fp_std: Optional[np.ndarray] = None,
        mask_channels: Sequence[int] = (),
        seed: Optional[int] = None,
    ):
        self.windows = list(windows)
        self.augment = augment
        self.fp_mean = fp_mean
        self.fp_std = fp_std
        self.mask_channels = sorted(set(mask_channels))
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        w = self.windows[idx]
        x = w["x"].astype(np.float32)
        y = w["y"].astype(np.float32)
        if self.augment:
            x, y, _ = apply_geometric_aug(x, y, rng=self._rng, fp_mean=self.fp_mean, fp_std=self.fp_std)
        for c in self.mask_channels:
            x[c] = 0.0
        return torch.from_numpy(x), torch.from_numpy(y).unsqueeze(0), w["fire_id"]

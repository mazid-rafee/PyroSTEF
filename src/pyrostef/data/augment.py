"""Flip / rot90 augmentation that also rotates angle-valued channels.

Flipping or rotating a raster moves pixels but not the angles they store, so
wind direction and aspect (channels 11, 17, 23) are converted to unit vectors,
transformed with the same geometric operation and converted back. Angles are
handled in degrees after undoing the FirePred z-score.

Image convention: +column = east, +row = south. Unit vector = (u_east, v_north).
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np

from pyrostef.channels import DIRECTIONAL_CHANNELS


def deg_to_unit_uv(degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compass degrees (0=N, 90=E) to (u_east, v_north)."""
    rad = np.deg2rad(degrees.astype(np.float64))
    return np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)


def unit_uv_to_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    deg = np.mod(np.rad2deg(np.arctan2(u.astype(np.float64), v.astype(np.float64))), 360.0)
    deg = np.where(deg >= (360.0 - 1e-6), 0.0, deg)
    return deg.astype(np.float32)


def transform_uv(
    u: np.ndarray, v: np.ndarray, *, hflip: bool = False, vflip: bool = False, rot90_k: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Vector transform matching np.rot90 (counter-clockwise) then flips on the raster."""
    for _ in range(int(rot90_k) % 4):
        u, v = -v, u
    if hflip:
        u = -u
    if vflip:
        v = -v
    return u, v


def remap_angle_field(
    degrees: np.ndarray, *, hflip: bool = False, vflip: bool = False, rot90_k: int = 0
) -> np.ndarray:
    u, v = deg_to_unit_uv(degrees)
    u, v = transform_uv(u, v, hflip=hflip, vflip=vflip, rot90_k=rot90_k)
    return unit_uv_to_deg(u, v)


def _remap_directional_channels(
    x: np.ndarray,
    *,
    hflip: bool,
    vflip: bool,
    rot90_k: int,
    fp_mean: Optional[np.ndarray],
    fp_std: Optional[np.ndarray],
) -> np.ndarray:
    if not (hflip or vflip or rot90_k % 4):
        return x
    for ch, meta in DIRECTIONAL_CHANNELS.items():
        if fp_mean is not None and fp_std is not None:
            mean = float(fp_mean[meta["fp_slot"]])
            std = max(float(fp_std[meta["fp_slot"]]), 0.1)
            raw = x[ch].astype(np.float32) * std + mean
            remapped = remap_angle_field(raw, hflip=hflip, vflip=vflip, rot90_k=rot90_k)
            x[ch] = np.clip((remapped - mean) / std, -5.0, 5.0)
        else:
            x[ch] = remap_angle_field(x[ch], hflip=hflip, vflip=vflip, rot90_k=rot90_k)
    return x


def apply_geometric_aug(
    x: np.ndarray,
    y: np.ndarray,
    *,
    hflip: Optional[bool] = None,
    vflip: Optional[bool] = None,
    rot90_k: Optional[int] = None,
    rng: Optional[random.Random] = None,
    fp_mean: Optional[np.ndarray] = None,
    fp_std: Optional[np.ndarray] = None,
    correct_directional: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Random (or given) flips and rot90 on x (C, T, H, W) and y (H, W)."""
    rng = rng or random
    do_h = bool(rng.random() > 0.5) if hflip is None else bool(hflip)
    do_v = bool(rng.random() > 0.5) if vflip is None else bool(vflip)
    k = int(rng.randint(0, 3) if rot90_k is None else rot90_k) % 4

    x = x.astype(np.float32, copy=True)
    y = y.astype(np.float32, copy=True)
    if do_h:
        x = np.flip(x, axis=-1).copy()
        y = np.flip(y, axis=-1).copy()
    if do_v:
        x = np.flip(x, axis=-2).copy()
        y = np.flip(y, axis=-2).copy()
    if k:
        x = np.rot90(x, k, axes=(-2, -1)).copy()
        y = np.rot90(y, k, axes=(-2, -1)).copy()
    if correct_directional:
        x = _remap_directional_channels(
            x, hflip=do_h, vflip=do_v, rot90_k=k, fp_mean=fp_mean, fp_std=fp_std
        )
    return x, y, {"hflip": do_h, "vflip": do_v, "rot90_k": k}

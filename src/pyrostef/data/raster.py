"""Read TS-SatFire GeoTIFFs and resample FirePred onto the VIIRS grid.

Each observation day of a fire has three rasters that share a date stem:
``VIIRS_Day/<date>_VIIRS_Day.tif`` (bands 1-6 reflectance/BT, band 8 BA),
``VIIRS_Night/<date>_VIIRS_Night.tif`` and ``FirePred/<date>_FirePred.tif``.
FirePred can sit on a coarser grid than VIIRS, so it is reprojected onto the
VIIRS grid before the shared center crop.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from pyrostef.channels import CATEGORICAL_FP_SLOTS, FP_BAND_IDX, SAT_MEAN, SAT_STD


@dataclass(frozen=True)
class GeoRef:
    crs: object
    transform: object
    width: int
    height: int

    def same_grid(self, other: "GeoRef") -> bool:
        if (self.width, self.height) != (other.width, other.height) or self.crs != other.crs:
            return False
        a = np.array(self.transform, dtype=np.float64)
        b = np.array(other.transform, dtype=np.float64)
        return bool(np.allclose(a, b, atol=1e-12, rtol=0.0))


def _georef(src) -> GeoRef:
    return GeoRef(crs=src.crs, transform=src.transform, width=src.width, height=src.height)


def center_crop(arr: np.ndarray, cs: int, H: int, W: int) -> np.ndarray:
    r0 = max(0, (H - cs) // 2)
    c0 = max(0, (W - cs) // 2)
    return arr[..., r0 : r0 + cs, c0 : c0 + cs]


def read_viirs_ref(day_path: str) -> GeoRef:
    with rasterio.open(day_path) as src:
        return _georef(src)


def load_viirs(fire_dir: str, day_path: str) -> tuple[np.ndarray, GeoRef]:
    """Eight VIIRS channels (six day, two night), z-scored, and the VIIRS grid."""
    with rasterio.open(day_path) as src:
        ref = _georef(src)
        bands = src.read([1, 2, 3, 4, 5, 6]).astype(np.float32)
    night_path = os.path.join(
        fire_dir, "VIIRS_Night", os.path.basename(day_path).replace("_VIIRS_Day", "_VIIRS_Night")
    )
    night = np.zeros((2, ref.height, ref.width), dtype=np.float32)
    if os.path.exists(night_path):
        with rasterio.open(night_path) as src:
            n = src.read([1, 2]).astype(np.float32)
        if n.shape[0] >= 2:
            night = n[:2]
    sat = np.concatenate([bands, night], axis=0)
    mean = np.asarray(SAT_MEAN, dtype=np.float32).reshape(-1, 1, 1)
    std = np.asarray(SAT_STD, dtype=np.float32).reshape(-1, 1, 1)
    sat = (sat - mean) / (std + 1e-8)
    return np.nan_to_num(sat, nan=0.0, posinf=0.0, neginf=0.0), ref


def load_firepred(fire_dir: str, day_path: str) -> tuple[Optional[np.ndarray], Optional[GeoRef]]:
    """The 18 kept FirePred bands on their native grid, or (None, None) if missing."""
    fp_path = os.path.join(
        fire_dir, "FirePred", os.path.basename(day_path).replace("_VIIRS_Day", "_FirePred")
    )
    if not os.path.exists(fp_path):
        return None, None
    with rasterio.open(fp_path) as src:
        if src.count < 19:
            return None, None
        arr = src.read([i + 1 for i in FP_BAND_IDX]).astype(np.float32)
        return arr, _georef(src)


def load_ba_mask(day_path: str) -> Optional[np.ndarray]:
    """Burned-area mask from band 8 of the VIIRS day raster (finite pixels = burned)."""
    with rasterio.open(day_path) as src:
        if src.count < 8:
            return None
        return np.isfinite(src.read(8).astype(np.float32)).astype(np.float32)


def align_firepred_to_viirs(fp_raw: np.ndarray, fp_ref: GeoRef, viirs_ref: GeoRef) -> np.ndarray:
    """Resample (18, H, W) FirePred onto the VIIRS grid (land cover nearest, rest bilinear)."""
    if fp_raw.shape[0] != len(FP_BAND_IDX):
        raise ValueError(f"expected {len(FP_BAND_IDX)} FirePred bands, got {fp_raw.shape[0]}")
    if fp_ref.same_grid(viirs_ref):
        return fp_raw.astype(np.float32, copy=False)
    out = np.zeros((fp_raw.shape[0], viirs_ref.height, viirs_ref.width), dtype=np.float32)
    for slot in range(fp_raw.shape[0]):
        reproject(
            source=np.asarray(fp_raw[slot], dtype=np.float32),
            destination=out[slot],
            src_transform=fp_ref.transform,
            src_crs=fp_ref.crs,
            dst_transform=viirs_ref.transform,
            dst_crs=viirs_ref.crs,
            resampling=Resampling.nearest if slot in CATEGORICAL_FP_SLOTS else Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=0.0,
        )
    return out


def load_firepred_on_viirs(fire_dir: str, day_path: str, viirs_ref: GeoRef) -> Optional[np.ndarray]:
    fp_raw, fp_ref = load_firepred(fire_dir, day_path)
    if fp_raw is None or fp_ref is None:
        return None
    fp_raw = np.nan_to_num(fp_raw, nan=0.0, posinf=0.0, neginf=0.0)
    return align_firepred_to_viirs(fp_raw, fp_ref, viirs_ref)

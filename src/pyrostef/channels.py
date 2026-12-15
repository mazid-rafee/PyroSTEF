"""Input layout of a PyroSTEF window: (27 channels, T observations, 256, 256).

Channel order per observation:
  0-7    VIIRS: daytime I1-I5 and M11, night-time I4 and I5 (z-scored)
  8-25   18 environmental (FirePred) covariates, aligned to the VIIRS grid
  26     observation-specific burned-area (BA) mask
"""

from __future__ import annotations

N_CHANNELS = 27
CROP_SIZE = 256

# FirePred source bands kept as model inputs (source index 2, total precipitation, is dropped).
FP_BAND_IDX: list[int] = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
FP_CHANNEL_OFFSET = 8
BA_CHANNEL = 26

# Environmental covariates (zeroed in the ENV-0 configuration).
ENV_CHANNELS: tuple[int, ...] = tuple(range(8, 26))
# GFS forecast covariates (zeroed in all reported runs).
FORECAST_CHANNELS: tuple[int, ...] = (22, 23, 24, 25)

_FP_SLOT_WIND_DIR = FP_BAND_IDX.index(4)
_FP_SLOT_ASPECT = FP_BAND_IDX.index(10)
_FP_SLOT_LANDCOVER = FP_BAND_IDX.index(13)
_FP_SLOT_FCST_WIND_DIR = FP_BAND_IDX.index(16)

# Land cover is resampled with nearest neighbour; all other FirePred bands bilinearly.
CATEGORICAL_FP_SLOTS: set[int] = {_FP_SLOT_LANDCOVER}

# Angle-valued channels whose values must be rotated together with the raster
# during flip / rot90 augmentation. Keys are model channels.
DIRECTIONAL_CHANNELS: dict[int, dict] = {
    11: {"name": "wind_direction", "fp_slot": _FP_SLOT_WIND_DIR},
    17: {"name": "aspect", "fp_slot": _FP_SLOT_ASPECT},
    23: {"name": "forecast_wind_direction", "fp_slot": _FP_SLOT_FCST_WIND_DIR},
}

SAT_MEAN = [18.76488, 27.441864, 20.584806, 305.99478, 294.31738, 14.625097, 276.4207, 275.16766]
SAT_STD = [15.911591, 14.879259, 10.832616, 21.761852, 24.703484, 9.878246, 40.64329, 40.7657]

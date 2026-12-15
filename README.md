# PyroSTEF

**Spatiotemporal Fusion of Multispectral Satellite Observations and Environmental Context for Wildfire Progression Forecasting**

---

## Overview

PyroSTEF forecasts the burned-area (BA) increment at the next available observation on the [TS-SatFire](https://doi.org/10.1038/s41597-025-06271-3) benchmark. Each sample stacks six historical observations, and each observation has 27 input channels:

- 8 VIIRS channels (daytime I1–I5 and M11, night-time I4 and I5)
- the observation-specific BA mask
- 18 spatially aligned environmental covariates: vegetation, weather, fire danger and drought, terrain and land cover. Four of these are GFS forecast channels, which are set to zero in all reported runs.

The model has two stages:

1. **Spatial encoder-decoder.** A squeeze-and-excitation U-Net with an ASPP bottleneck learns multiscale features. All of its convolutions have a temporal kernel size of 1, so each observation is processed with shared weights and the decoder returns one feature map per observation.
2. **Global learned temporal fusion.** The per-observation features are combined with weights learned for the whole dataset:

   w_t = softmax(ℓ_t + s·p_t),  Z = Σ_t w_t F_t

   Here ℓ holds six trainable logits, s is a trainable scalar and p is a fixed linear prior over observation order that increases toward the most recent observation. Training starts from uniform weights. The fusion stage adds seven parameters, for 24,279,568 in total. A 2D head then predicts the progression probability map.

---

## Main results

The test population is 561 windows from the 21 BA-valid 2021 test fires. All models use one common preprocessing and evaluation protocol. Values are means ± sample SD over five training seeds {7, 17, 29, 42, 101}. Decision thresholds were selected on validation data only.

| Configuration | Observations | Micro-F1 | Micro-IoU | Macro-F1 |
|---|---|---|---|---|
| **PyroSTEF** | 6 | **0.612 ± 0.023** | **0.441 ± 0.024** | **0.405 ± 0.007** |
| ENV-0 (no environmental covariates) | 6 | 0.541 ± 0.019 | 0.371 ± 0.018 | 0.353 ± 0.017 |
| TS2 (two observations, mean pooling) | 2 | 0.404 ± 0.025 | 0.253 ± 0.020 | 0.269 ± 0.022 |
| UNIFORM (frozen 1/6 weights) | 6 | 0.235 ± 0.050 | 0.134 ± 0.032 | 0.201 ± 0.021 |
| TS-SatFire architectures, retrained (5 configurations) | 2 or 6 | 0.371 to 0.398 | 0.228 to 0.248 | 0.246 to 0.267 |

- **Micro metrics** pool TP, FP and FN pixels over all test windows.
- **Macro-F1** is the unweighted mean of per-fire F1 over the 21 fires. Two of these fires contain no positive target pixels and score 0. Over the 19 fires with positive pixels (559 windows), PyroSTEF macro-F1 is 0.447 ± 0.008; micro-F1 is unchanged (0.612 ± 0.023).
Contrasts in micro-F1. ΔF1 is the mean ± SD over seeds; intervals are 95% fire-cluster bootstrap intervals.

| Contrast | Seeds | ΔF1 | 95% CI |
|---|---|---|---|
| PyroSTEF vs UNIFORM (initialization-paired) | 4 | +0.386 ± 0.052 | [0.254, 0.467] |
| PyroSTEF vs TS2 | 5 | +0.208 ± 0.032 | [0.164, 0.241] |
| PyroSTEF vs ENV-0 | 5 | +0.071 ± 0.029 | [0.007, 0.116] |

How the intervals were computed:

- Each interval uses a nested bootstrap with 2,000 replicates. The 21 test fires are resampled with replacement, and both models in a contrast are scored on the same resampled fires.
- Micro-F1 is recomputed per seed from pooled pixel counts, then averaged over seeds. The interval is the 2.5th to 97.5th percentile.
- Seeds are not resampled, so the intervals describe fire-sampling uncertainty for the trained models.
- For PyroSTEF vs UNIFORM, seeds 7, 17, 29 and 101 started from identical initial weights. Seed 42 could not be paired because its initialization was not saved; its difference (+0.339) is reported separately.

The learned fusion gives the most recent observation a mean weight of 0.616 (range 0.584 to 0.640 across seeds) and the oldest a mean weight of 0.036.

---

## Code

```
src/pyrostef/
  model.py        # PyroSTEF, SpatialEncoderDecoder, GlobalTemporalFusion
  configs.py      # the four configurations and shared training settings
  channels.py     # 27-channel input layout and constants
  losses.py       # 0.5 Dice + 0.3 focal + 0.2 weighted BCE
  metrics.py      # micro / per-fire metrics, validation threshold sweep
  train.py        # train + evaluate entry point
  stats.py        # FirePred normalization statistics
  data/
    manifest.py   # which windows form train / val / test
    raster.py     # GeoTIFF reading, FirePred-to-VIIRS alignment
    normalize.py  # FirePred z-score and statistics
    augment.py    # flips / rot90 that also rotate wind and aspect angles
    windows.py    # window construction and in-memory dataset
tests/
```

| Configuration (`--config`) | Observations | Temporal pooling | Masked channels |
|---|---|---|---|
| `pyrostef` | 6 | global learned fusion | GFS forecast (22–25) |
| `env0` | 6 | global learned fusion | environmental (8–25) |
| `uniform` | 6 | fusion frozen at 1/6 | GFS forecast (22–25) |
| `ts2` | 2 | arithmetic mean | GFS forecast (22–25) |

Shared training settings (`TrainConfig` in `configs.py`): AdamW with learning rate 5 × 10⁻⁴ and weight decay 10⁻⁴, one-cycle schedule, 60 epochs, batch size 8, gradient clipping at 1.0, mixed precision, positive-class weight 112.88. Training augmentation uses random flips and 90° rotations, and wind direction and aspect angles are rotated with the raster.

---

## Installation

Requires Python 3.10 or later. Training needs a CUDA GPU; the reported runs used NVIDIA A100 80 GB GPUs.

```bash
git clone https://github.com/mazid-rafee/PyroSTEF.git
cd PyroSTEF
pip install -e ".[test]"
pytest
```

## Data

Download TS-SatFire from [Kaggle](https://www.kaggle.com/datasets/z789456sx/ts-satfire) (CC BY 4.0). Each fire folder holds `VIIRS_Day/`, `VIIRS_Night/` and `FirePred/` GeoTIFFs named by date.

The windows used for training and evaluation come from a manifest JSON:

```json
{
  "windows": [
    {"split": "train", "fire_id": "20778186", "label_idx": 7, "target_key": "train|20778186|7"},
    {"split": "test",  "fire_id": "24461899", "label_idx": 5, "target_key": "test|24461899|5"}
  ],
  "eval_subsets": {"test18": ["test|24461899|5"]},
  "fires": {
    "20778186": {"fire_dir": "2020/20778186",
                 "day_files": ["VIIRS_Day/2020-08-01_VIIRS_Day.tif", "..."]}
  }
}
```

- `label_idx` = L indexes the fire's ordered `day_files`. Inputs are days L−T … L−1, and the target is the pixels that become burned between day L−1 and day L.
- `fires` is optional. Without it, each fire is found as a folder named `fire_id` under the data root, and its days are its sorted `VIIRS_Day/*.tif` files.
- `eval_subsets` is optional; each subset is a list of test `target_key`s that is evaluated separately.
- The paper uses 983 train, 135 validation and 561 test windows, with test subsets of 553 and 531 windows.

## Usage

**1. FirePred normalization statistics** (training windows only):

```bash
python -m pyrostef.stats --data-root /path/to/ts-satfire --manifest windows.json --out fp_stats.npz
```

**2. Train and evaluate.** Run each configuration per seed. To pair PyroSTEF and UNIFORM on the same initial weights, export them from the PyroSTEF run and load them into the UNIFORM run:

```bash
SEED=7
COMMON="--data-root /path/to/ts-satfire --manifest windows.json --stats fp_stats.npz --seed $SEED"

python -m pyrostef.train --config pyrostef $COMMON --run-dir runs/pyrostef_seed$SEED \
  --export-init runs/inits/init_seed$SEED.pt
python -m pyrostef.train --config uniform  $COMMON --run-dir runs/uniform_seed$SEED \
  --load-init runs/inits/init_seed$SEED.pt
python -m pyrostef.train --config env0     $COMMON --run-dir runs/env0_seed$SEED
python -m pyrostef.train --config ts2      $COMMON --run-dir runs/ts2_seed$SEED
```

For a quick check of the setup, add `--epochs 1 --max-windows 4`.

Each run does the following:

- trains for 60 epochs and keeps the checkpoint with the best validation F1 at a threshold of 0.5 (`checkpoints/best.pth`)
- sweeps decision thresholds from 0.01 to 0.99 on validation data and writes `selected_threshold.json`
- evaluates once on the test windows and on each `eval_subsets` entry (`evaluations/*.json`, with micro, macro and per-fire metrics)
- writes `training_history.csv` (including the fusion weights per epoch) and `run_summary.json`

Trained checkpoints and per-seed prediction outputs are available from the corresponding author on reasonable request.

---

## Contact

Md Abdullah Al Mazid: mazid.rafee@gmail.com

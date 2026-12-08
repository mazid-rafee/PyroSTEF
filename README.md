# PyroSTEF

**Spatiotemporal Fusion of Multispectral Satellite Observations and Environmental Context for Wildfire Progression Forecasting**

Md Abdullah Al Mazid and Naphtali Rishe
High Performance Database Research Center, Knight Foundation School of Computing and Information Sciences, Florida International University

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

The spatial backbone, composite loss and two-observation mean-pooling baseline follow the design of [SpaSE-UNet3D](https://doi.org/10.3390/s26165116); see [License and attribution](#license-and-attribution).

---

## Main results

The test population is 561 windows from the 21 BA-valid 2021 test fires. All models use one common preprocessing and evaluation protocol (the *aligned protocol*). Values are means ± sample SD over five training seeds {7, 17, 29, 42, 101}. Decision thresholds were selected on validation data only.

| Configuration | Observations | Micro-F1 | Micro-IoU | Macro-F1 |
|---|---|---|---|---|
| **PyroSTEF (E1)** | 6 | **0.612 ± 0.023** | **0.441 ± 0.024** | **0.405 ± 0.007** |
| ENV-0 (no environmental covariates) | 6 | 0.541 ± 0.019 | 0.371 ± 0.018 | 0.353 ± 0.017 |
| TS2 (SpaSE-style mean pooling) | 2 | 0.404 ± 0.025 | 0.253 ± 0.020 | 0.269 ± 0.022 |
| UNIFORM (frozen 1/6 weights) | 6 | 0.235 ± 0.050 | 0.134 ± 0.032 | 0.201 ± 0.021 |
| TS-SatFire architectures, retrained (5 configurations)\* | 2 or 6 | 0.371 to 0.398 | 0.228 to 0.248 | 0.246 to 0.267 |

- **Micro metrics** pool TP, FP and FN pixels over all test windows.
- **Macro-F1** is the unweighted mean of per-fire F1 over the 21 fires. Two of these fires contain no positive target pixels and score 0. Over the 19 fires with positive pixels (559 windows), PyroSTEF macro-F1 is 0.447 ± 0.008; micro-F1 is unchanged (0.612 ± 0.023).
- \*The baseline row is taken from the paper. The code and run outputs for these baselines are not included in this repository.

Contrasts in micro-F1. ΔF1 is the mean ± SD over seeds; intervals are 95% fire-cluster bootstrap intervals.

| Contrast | Seeds | ΔF1 | 95% CI |
|---|---|---|---|
| E1 vs UNIFORM (initialization-paired) | 4 | +0.386 ± 0.052 | [0.254, 0.467] |
| E1 vs TS2 | 5 | +0.208 ± 0.032 | [0.164, 0.241] |
| E1 vs ENV-0 | 5 | +0.071 ± 0.029 | [0.007, 0.116] |

How the intervals were computed:

- Each interval uses a nested bootstrap with 2,000 replicates. The 21 test fires are resampled with replacement, and both models in a contrast are scored on the same resampled fires.
- Micro-F1 is recomputed per seed from pooled pixel counts, then averaged over seeds. The interval is the 2.5th to 97.5th percentile.
- Seeds are not resampled, so the intervals describe fire-sampling uncertainty for the trained models.
- For E1 vs UNIFORM, seeds 7, 17, 29 and 101 started from identical initial weights. Seed 42 could not be paired because its E1 initialization was not saved; its difference (+0.339) is reported separately.

The learned fusion gives the most recent observation a mean weight of 0.616 (range 0.584 to 0.640 across seeds) and the oldest a mean weight of 0.036.

**Scope.** Scores refer to the benchmark-defined target: positive changes in the observed BA mask between consecutive observations. The 2021 test population was also used during protocol development and single-seed exploration, so it is not an untouched holdout. No independent later-season evaluation is included.

---

## Configurations and code

| Paper name | Arm id (`--arm`) | Config file | Difference from E1 |
|---|---|---|---|
| PyroSTEF (E1) | `V2-E1-TS6` | `configs/experiments/v2/e1_recency_ts6.yaml` | none |
| ENV-0 | `V2-ENV0-TS6` | `configs/experiments/v2/env0_recency_ts6.yaml` | model channels 8 to 25 set to zero |
| TS2 | `V2-P4B-TS2` | `configs/experiments/v2/spase_meanpool_ts2.yaml` | two observations, arithmetic mean |
| UNIFORM | `V2-E1-UNIFORM-TS6` | `configs/experiments/v2/e1_frozen_uniform_ts6.yaml` | fusion weights frozen at 1/6 |

Shared training settings are in `configs/experiments/v2/_shared_train.yaml`:

- loss: 0.5 Dice + 0.3 focal + 0.2 weighted BCE
- optimizer: AdamW, learning rate 5 × 10⁻⁴, one-cycle schedule
- 60 epochs, batch size 8, mixed precision

The aligned protocol is `configs/protocol/v2_corrected.yaml`; inside the code it is called "V2".

Some names in the code differ from the paper:

| Component | Paper name | Code location and name |
|---|---|---|
| Full model | PyroSTEF | `RecencyFusionUNet3D` in `src/wtp/models/recency_fusion.py` |
| Fusion block | global learned temporal fusion | `RecencyAwareTemporalFusion` in the same file |
| Backbone | spatial encoder-decoder | `MeanPoolUNet3D` in `src/wtp/models/spase_backbone.py` |

```
configs/                # protocol, experiment and path settings
src/wtp/
  models/               # backbone and learned temporal fusion
  data/v2/              # alignment, normalization, windows, augmentation
  train/                # training loop, losses, launch gate
  eval/                 # micro and per-fire metrics
  protocol/             # resolved configs and integrity checks
scripts/                # protocol preparation, train/eval, threshold sweep
tests/                  # unit and integration tests
docs/                   # attribution, protocol notes, curated result files
```

`scripts/phase4c_*` and `experiments/phase4c/` are earlier single-seed development scripts. They are not needed to reproduce the reported results.

---

## Installation

Requires Python 3.10 or later. Training needs a CUDA GPU; the reported runs used NVIDIA A100 80 GB GPUs.

```bash
git clone https://github.com/mazid-rafee/PyroSTEF.git
cd PyroSTEF
pip install -e ".[train]"    # numpy, pyyaml, torch, rasterio, tqdm, scikit-learn
pip install pytest           # for the test suite
```

## Data

Download TS-SatFire from [Kaggle](https://www.kaggle.com/datasets/z789456sx/ts-satfire); it is licensed CC BY 4.0. Then set `data.root` in `configs/paths.yaml` to the dataset folder. The dataset is read in place, so do not copy it into this repository.

> **Note.** The full pipeline currently runs only on the authors' machine.
>
> - `configs/paths.yaml` contains absolute paths on that machine, including `project.root`; run directories must be inside the project root.
> - The data loaders import helper modules (`phase3a_fp_*`, `phase4b_*`) from local directories set under `phase3a` and `phase4b`.
> - They read the window manifests set under `phase4a`, the frozen window lists (`population_*.json`) and the normalization file `fp_stats_matched.npz`.
>
> None of these external files are in this repository yet.

---

## Usage

**1. Check the setup and build the protocol artifacts:**

```bash
python scripts/verify_external_refs.py
python scripts/prepare_v2_protocol.py      # writes outputs/v2_protocol/, including fp_stats_matched_v2.npz
python scripts/v2_integrity_gate.py
pytest tests/v2
```

**2. Dry run.** By default the script runs a short forward pass on a few windows:

```bash
python scripts/v2_train_eval.py --arm V2-E1-TS6 --forecast-policy mask_zero
```

**3. Full training and evaluation.** Full runs need `--no-dry-run --i-understand-full-train`. To pair E1 and UNIFORM on the same initial weights, export the initial backbone from the E1 run and load it into the UNIFORM run:

```bash
SEED=7
python scripts/v2_train_eval.py --arm V2-E1-TS6 --forecast-policy mask_zero \
  --no-dry-run --i-understand-full-train --seed $SEED --run-dir runs/e1_seed$SEED \
  --export-init-backbone outputs/inits/backbone_init_seed$SEED.pt

python scripts/v2_train_eval.py --arm V2-E1-UNIFORM-TS6 --forecast-policy mask_zero \
  --no-dry-run --i-understand-full-train --seed $SEED --run-dir runs/uniform_seed$SEED \
  --load-init-backbone outputs/inits/backbone_init_seed$SEED.pt

python scripts/v2_train_eval.py --arm V2-ENV0-TS6 --forecast-policy mask_zero \
  --no-dry-run --i-understand-full-train --seed $SEED --run-dir runs/env0_seed$SEED

python scripts/v2_train_eval.py --arm V2-P4B-TS2 --forecast-policy mask_zero \
  --no-dry-run --i-understand-full-train --seed $SEED --run-dir runs/ts2_seed$SEED
```

Each run does the following:

- trains for 60 epochs
- selects the checkpoint by validation F1 at a threshold of 0.5
- sweeps decision thresholds from 0.01 to 0.99 on validation and writes the result to `selected_threshold.json`
- evaluates once on the 561 test windows and on two sensitivity subsets (553 and 531 windows)

`--forecast-policy mask_zero` sets the four GFS forecast channels (22 to 25) to zero, as in all reported runs.

## Reported outputs

Curated copies of the result files behind the paper are in `docs/research_outputs/`:

| File | Contents |
|---|---|
| `v2_multiseed/reports/PUBLICATION_RESULTS_TABLE.csv` | per-configuration metrics across seeds |
| `v2_multiseed/reports/FINAL_bootstrap.json` | fire-cluster bootstrap intervals |
| `v2_multiseed/reports/FINAL_per_fire_paired_deltas.json` | per-fire contrasts |
| `v2_multiseed/reports/FINAL_val_test_gaps.json` | validation and test scores, selected thresholds |
| `v2_manuscript_prep/tables/TABLE3_e1_uniform_init_pairing.csv` | E1 and UNIFORM initialization pairing |
| `v2_manuscript_prep/tables/TABLE_S4_learned_temporal_weights.csv` | learned fusion weights per seed |
| `v2_protocol/fp_stats_matched_v2.json` | FirePred normalization statistics (1,523 fire-days from 82 training fires) |

Trained checkpoints and per-seed prediction outputs are available from the corresponding author on reasonable request.

---

## License and attribution

- **Spatial backbone.** `src/wtp/models/spase_backbone.py` reimplements the SEUNet3D backbone from DeepFire-Forecaster, which is MIT-licensed (Copyright (c) 2026 Nikoloas Mavros). The MIT permission notice applies to the portions derived from that work. The learned temporal fusion (`src/wtp/models/recency_fusion.py`) is original to this project.
- **Dataset.** TS-SatFire (Zhao, Gerard and Ban) is licensed CC BY 4.0 and is not redistributed here.
- **Source code.** No code is copied from the TS-SatFire repository, which declares no license.
- **Details.** See `docs/ATTRIBUTION.md`.

A license for the PyroSTEF code itself has not been declared yet.

## Contact

Md Abdullah Al Mazid: mazid.rafee@gmail.com

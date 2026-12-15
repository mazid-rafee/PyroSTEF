"""Experiment configurations and shared training settings."""

from __future__ import annotations

from dataclasses import dataclass, field

from pyrostef.channels import ENV_CHANNELS


@dataclass(frozen=True)
class Experiment:
    name: str
    ts: int
    fusion: str  # "learned" | "uniform" | "mean"
    mask_channels: tuple[int, ...] = ()
    description: str = ""


EXPERIMENTS: dict[str, Experiment] = {
    "pyrostef": Experiment(
        "pyrostef", ts=6, fusion="learned",
        description="Full model: six observations, global learned temporal fusion.",
    ),
    "env0": Experiment(
        "env0", ts=6, fusion="learned", mask_channels=ENV_CHANNELS,
        description="Environmental covariates (channels 8-25) set to zero.",
    ),
    "uniform": Experiment(
        "uniform", ts=6, fusion="uniform",
        description="Fusion weights frozen at 1/6.",
    ),
    "ts2": Experiment(
        "ts2", ts=2, fusion="mean",
        description="Two observations combined by arithmetic mean.",
    ),
}


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 60
    batch_size: int = 8
    lr: float = 5e-4
    weight_decay: float = 1e-4
    pct_start: float = 0.1
    grad_clip: float = 1.0
    amp: bool = True
    drop_last: bool = True
    pos_weight: float = 112.87821151853076
    select_threshold: float = 0.5
    threshold_grid: tuple[float, float, float] = (0.01, 0.99, 0.01)
    mask_forecast: bool = True
    loss_weights: dict = field(default_factory=lambda: {"dice": 0.5, "focal": 0.3, "bce": 0.2})

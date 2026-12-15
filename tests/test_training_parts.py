import numpy as np
import torch

from pyrostef.configs import EXPERIMENTS
from pyrostef.losses import ProgressionLoss
from pyrostef.metrics import evaluate, threshold_sweep
from pyrostef.model import PyroSTEF


def test_loss_backward_finite():
    model = PyroSTEF(max_t=6)
    y = torch.zeros(2, 1, 32, 32)
    y[:, :, 4:8, 4:8] = 1.0
    loss = ProgressionLoss(pos_weight=112.87821151853076)(model(torch.randn(2, 27, 6, 32, 32)), y)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_threshold_grid():
    logits = torch.full((2, 1, 4, 4), -10.0)
    labels = torch.zeros_like(logits)
    logits[0, 0, 0, 0] = 10.0
    labels[0, 0, 0, 0] = 1.0
    sweep = threshold_sweep(logits, labels, 0.01, 0.99, 0.01)
    assert sweep["n_thresholds"] == 99
    assert abs(sweep["rows"][0]["thr"] - 0.01) < 1e-9
    assert abs(sweep["rows"][-1]["thr"] - 0.99) < 1e-9
    assert sweep["best_f1"] > 0.99


class _Const(torch.nn.Module):
    def forward(self, x):
        return x[:, :1, 0] * 20 - 10


def test_evaluate_micro_and_per_fire():
    data = []
    for fid, hit in (("a", True), ("b", False)):
        x = torch.zeros(27, 1, 4, 4)
        y = torch.zeros(1, 4, 4)
        y[0, 0, 0] = 1.0
        if hit:
            x[0, 0, 0, 0] = 1.0
        data.append((x, y, fid))
    res = evaluate(_Const(), data, torch.device("cpu"), 0.5, use_amp=False, batch_size=2)
    assert res["tp"] == 1 and res["fn"] == 1 and res["fp"] == 0
    assert abs(res["per_fire"]["a"]["f1"] - 1.0) < 1e-6
    assert res["per_fire"]["b"]["f1"] < 1e-6
    assert abs(res["macro_f1"] - 0.5) < 1e-6


def test_experiments():
    assert EXPERIMENTS["pyrostef"].ts == 6 and EXPERIMENTS["pyrostef"].fusion == "learned"
    assert EXPERIMENTS["env0"].mask_channels == tuple(range(8, 26))
    assert EXPERIMENTS["uniform"].fusion == "uniform"
    assert EXPERIMENTS["ts2"].ts == 2 and EXPERIMENTS["ts2"].fusion == "mean"


def test_window_dataset_masks_after_augmentation():
    from pyrostef.data.windows import WindowDataset

    x = np.ones((27, 2, 8, 8), dtype=np.float16)
    ds = WindowDataset(
        [{"x": x, "y": np.zeros((8, 8), np.float16), "fire_id": "f", "target_key": "k"}],
        augment=True, fp_mean=np.zeros(18, np.float32), fp_std=np.ones(18, np.float32),
        mask_channels=(22, 23, 24, 25), seed=0,
    )
    xb, yb, fid = ds[0]
    assert xb.shape == (27, 2, 8, 8) and yb.shape == (1, 8, 8) and fid == "f"
    assert float(xb[22:26].abs().max()) == 0.0

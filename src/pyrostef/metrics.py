"""Pixel-pooled (micro) and per-fire metrics, and validation threshold sweep."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader


def _autocast(device: torch.device, use_amp: bool):
    return torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda")


def scores(tp: float, fp: float, fn: float) -> dict[str, float]:
    return {
        "f1": 2 * tp / (2 * tp + fp + fn + 1e-8),
        "iou": tp / (tp + fp + fn + 1e-8),
        "precision": tp / (tp + fp + 1e-8),
        "recall": tp / (tp + fn + 1e-8),
    }


def _counts(pb: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float]:
    return (
        (pb * y).sum().item(),
        (pb * (1 - y)).sum().item(),
        ((1 - pb) * y).sum().item(),
    )


@torch.no_grad()
def validate(model, dl, criterion, device, use_amp: bool, thr: float = 0.5) -> tuple[float, float, float]:
    """Return (mean loss, micro F1, micro IoU) at a fixed threshold."""
    model.eval()
    tloss = tp = fp = fn = 0.0
    for xb, yb, _ in dl:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with _autocast(device, use_amp):
            pred = model(xb)
            loss = criterion(pred, yb)
        tloss += loss.item()
        a, b, c = _counts((torch.sigmoid(pred) > thr).float(), yb)
        tp, fp, fn = tp + a, fp + b, fn + c
    s = scores(tp, fp, fn)
    return tloss / max(len(dl), 1), s["f1"], s["iou"]


@torch.no_grad()
def collect_logits(model, dl, device, use_amp: bool) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits, labels = [], []
    for xb, yb, _ in dl:
        with _autocast(device, use_amp):
            pred = model(xb.to(device, non_blocking=True))
        logits.append(pred.detach().float().cpu())
        labels.append(yb.float().cpu())
    return torch.cat(logits, 0), torch.cat(labels, 0)


def threshold_sweep(
    logits: torch.Tensor,
    labels: torch.Tensor,
    thr_min: float = 0.01,
    thr_max: float = 0.99,
    thr_step: float = 0.01,
) -> dict[str, Any]:
    """Pick the threshold that maximizes micro F1. Use on validation data only."""
    probs = torch.sigmoid(logits)
    best_thr, best_f1 = 0.5, -1.0
    rows = []
    for thr in np.arange(thr_min, thr_max + 1e-12, thr_step):
        tp, fp, fn = _counts((probs > float(thr)).float(), labels)
        row = {"thr": float(thr), **scores(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn}
        rows.append(row)
        if row["f1"] > best_f1:
            best_f1, best_thr = row["f1"], float(thr)
    return {
        "best_thr": best_thr,
        "best_f1": best_f1,
        "selected_is_grid_ceiling": abs(best_thr - thr_max) < 1e-9,
        "n_thresholds": len(rows),
        "rows": rows,
    }


@torch.no_grad()
def evaluate(model, dataset, device, thr: float, use_amp: bool, batch_size: int = 8) -> dict[str, Any]:
    """Micro metrics pooled over all windows, plus per-fire metrics and macro F1."""
    dl = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    per_fire_counts: dict[str, dict[str, float]] = defaultdict(lambda: {"tp": 0.0, "fp": 0.0, "fn": 0.0, "n": 0})
    model.eval()
    for xb, yb, fire_ids in dl:
        xb = xb.to(device)
        yb = yb.to(device)
        with _autocast(device, use_amp):
            pred = model(xb)
        pb = (torch.sigmoid(pred) > thr).float()
        for j, fid in enumerate(fire_ids):
            m = per_fire_counts[fid]
            a, b, c = _counts(pb[j], yb[j])
            m["tp"] += a
            m["fp"] += b
            m["fn"] += c
            m["n"] += 1

    per_fire = {}
    atp = afp = afn = 0.0
    for fid, m in sorted(per_fire_counts.items()):
        per_fire[fid] = {**scores(m["tp"], m["fp"], m["fn"]), **m}
        atp, afp, afn = atp + m["tp"], afp + m["fp"], afn + m["fn"]
    return {
        **scores(atp, afp, afn),
        "macro_f1": float(np.mean([v["f1"] for v in per_fire.values()])) if per_fire else 0.0,
        "tp": atp,
        "fp": afp,
        "fn": afn,
        "n_windows": len(dataset),
        "n_fires": len(per_fire),
        "per_fire": per_fire,
    }

"""Train and evaluate one PyroSTEF configuration.

    python -m pyrostef.train --config pyrostef --data-root /data/ts-satfire \
        --manifest windows.json --stats fp_stats.npz --run-dir runs/pyrostef_seed7 --seed 7

Steps: train, keep the checkpoint with the best validation F1 at 0.5, pick the
decision threshold on validation data, then evaluate once on the test windows
and on each manifest ``eval_subsets`` entry.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pyrostef.channels import FORECAST_CHANNELS
from pyrostef.configs import EXPERIMENTS, Experiment, TrainConfig
from pyrostef.data import WindowDataset, load_fp_stats, load_manifest, preload_windows
from pyrostef.losses import ProgressionLoss
from pyrostef.metrics import collect_logits, evaluate, threshold_sweep, validate
from pyrostef.model import (
    backbone_state_dict,
    build_model,
    count_params,
    freeze_fusion_uniform,
    load_backbone_state_dict,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(model, dl, optimizer, scheduler, scaler, criterion, device, use_amp, grad_clip):
    model.train()
    tloss = tp = fp = fn = 0.0
    for xb, yb, _ in dl:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(xb)
            loss = criterion(pred, yb)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        tloss += loss.item()
        with torch.no_grad():
            pb = (torch.sigmoid(pred) > 0.5).float()
            tp += (pb * yb).sum().item()
            fp += (pb * (1 - yb)).sum().item()
            fn += ((1 - pb) * yb).sum().item()
    return tloss / max(len(dl), 1), 2 * tp / (2 * tp + fp + fn + 1e-8)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def run(
    exp: Experiment,
    cfg: TrainConfig,
    *,
    data_root: Path,
    manifest_path: Path,
    stats_path: Path,
    run_dir: Path,
    device: torch.device,
    max_windows: Optional[int] = None,
    export_init: Optional[Path] = None,
    load_init: Optional[Path] = None,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    use_amp = cfg.amp and device.type == "cuda"
    set_seed(cfg.seed)

    manifest = load_manifest(manifest_path, data_root)
    if manifest.pos_weight is not None:
        cfg.pos_weight = float(manifest.pos_weight)
    fp_mean, fp_std = load_fp_stats(stats_path)
    mask = sorted(set(exp.mask_channels) | (set(FORECAST_CHANNELS) if cfg.mask_forecast else set()))
    rows = {s: r[:max_windows] if max_windows else r for s, r in manifest.rows.items()}
    print(f"[{exp.name}] T={exp.ts} fusion={exp.fusion} masked channels={mask}", flush=True)
    print("windows: " + ", ".join(f"{s}={len(r)}" for s, r in rows.items()), flush=True)

    def preload(split: str) -> list[dict]:
        return preload_windows(rows[split], manifest.fires, exp.ts, fp_mean, fp_std, split_name=split)

    train_ds = WindowDataset(
        preload("train"), augment=True, fp_mean=fp_mean, fp_std=fp_std, mask_channels=mask, seed=cfg.seed
    )
    val_ds = WindowDataset(preload("val"), mask_channels=mask)
    train_dl = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0,
        pin_memory=device.type == "cuda", drop_last=cfg.drop_last and len(train_ds) > cfg.batch_size,
    )
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    set_seed(cfg.seed)
    model = build_model(exp.fusion, exp.ts).to(device)
    if load_init:
        obj = torch.load(load_init, map_location="cpu", weights_only=False)
        missing = load_backbone_state_dict(model, obj.get("backbone_state_dict", obj))
        if missing:
            raise RuntimeError(f"initial weights are missing keys: {missing[:8]}")
        if exp.fusion == "uniform":
            freeze_fusion_uniform(model)
        print(f"loaded initial weights from {load_init}", flush=True)
    if export_init:
        export_init.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"backbone_state_dict": backbone_state_dict(model), "seed": cfg.seed}, export_init)
        print(f"exported initial weights to {export_init}", flush=True)
    n_params = count_params(model)
    print(f"trainable parameters: {n_params:,}", flush=True)

    criterion = ProgressionLoss(
        cfg.pos_weight,
        dice_weight=cfg.loss_weights["dice"],
        focal_weight=cfg.loss_weights["focal"],
        bce_weight=cfg.loss_weights["bce"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, epochs=cfg.epochs, steps_per_epoch=max(len(train_dl), 1),
        pct_start=cfg.pct_start, anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    def fusion_weights():
        return model.fusion_weights(exp.ts).detach().cpu().tolist() if hasattr(model, "fusion_weights") else None

    ckpt_path = run_dir / "checkpoints" / "best.pth"
    ckpt_path.parent.mkdir(exist_ok=True)
    best_f1, best_ep, history = -1.0, 0, []
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        te = time.time()
        tl, tf = train_epoch(model, train_dl, optimizer, scheduler, scaler, criterion, device, use_amp, cfg.grad_clip)
        vl, vf, vi = validate(model, val_dl, criterion, device, use_amp, thr=cfg.select_threshold)
        fw = fusion_weights()
        is_best = vf > best_f1
        if is_best:
            best_f1, best_ep = vf, ep
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "experiment": exp.name,
                    "epoch": ep,
                    "best_val_f1": vf,
                    "seed": cfg.seed,
                    "ts": exp.ts,
                    "fusion": exp.fusion,
                    "mask_channels": mask,
                    "fusion_weights": fw,
                },
                ckpt_path,
            )
        history.append(
            {"epoch": ep, "train_loss": tl, "train_f1": tf, "val_loss": vl, "val_f1": vf, "val_iou": vi,
             "lr": optimizer.param_groups[0]["lr"], "epoch_sec": time.time() - te, "is_best": is_best,
             **({f"w{i}": w for i, w in enumerate(fw)} if fw else {})}
        )
        print(
            f"{ep:3d} tl={tl:.4f} tf={tf:.4f} vl={vl:.4f} vf={vf:.4f} vi={vi:.4f}"
            f"{' w=' + str([round(w, 3) for w in fw]) if fw else ''}{' *' if is_best else ''}",
            flush=True,
        )
    with open(run_dir / "training_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    logits, labels = collect_logits(model, val_dl, device, use_amp)
    sweep = threshold_sweep(logits, labels, *cfg.threshold_grid)
    thr = float(sweep["best_thr"])
    _write_json(run_dir / "selected_threshold.json", {"selected_threshold": thr, "checkpoint_epoch": best_ep, **sweep})
    del train_ds, train_dl

    test_windows = preload("test")
    eval_sets = {"test": test_windows}
    for name, keys in manifest.eval_subsets.items():
        keyset = set(keys)
        eval_sets[name] = [w for w in test_windows if w["target_key"] in keyset]
    evaluations = {}
    for name, wins in eval_sets.items():
        res = evaluate(model, WindowDataset(wins, mask_channels=mask), device, thr, use_amp, cfg.batch_size)
        _write_json(run_dir / "evaluations" / f"{name}.json", res)
        evaluations[name] = res
        print(f"{name}: n={res['n_windows']} F1={res['f1']:.4f} IoU={res['iou']:.4f} "
              f"macro-F1={res['macro_f1']:.4f}", flush=True)

    summary = {
        "experiment": exp.name,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "train_config": asdict(cfg),
        "masked_channels": mask,
        "n_params": n_params,
        "best_epoch": best_ep,
        "best_val_f1_at_select_threshold": best_f1,
        "selected_threshold": thr,
        "learned_temporal_weights": fusion_weights(),
        "train_minutes": (time.time() - t0) / 60.0,
        "evaluations": {k: {m: v[m] for m in ("f1", "iou", "macro_f1", "precision", "recall", "n_windows", "n_fires")}
                        for k, v in evaluations.items()},
    }
    _write_json(run_dir / "run_summary.json", summary)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train and evaluate PyroSTEF")
    ap.add_argument("--config", default="pyrostef", choices=sorted(EXPERIMENTS))
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--stats", type=Path, required=True, help="FirePred stats from pyrostef.stats")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--pos-weight", type=float, default=None)
    ap.add_argument("--keep-forecast", action="store_true", help="do not zero the GFS forecast channels")
    ap.add_argument("--max-windows", type=int, default=None, help="cap windows per split (quick checks)")
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--export-init", type=Path, default=None, help="save initial backbone weights")
    ap.add_argument("--load-init", type=Path, default=None, help="start from saved backbone weights")
    args = ap.parse_args(argv)

    cfg = TrainConfig()
    for name in ("seed", "epochs", "batch_size", "pos_weight"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    cfg.mask_forecast = not args.keep_forecast
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    run(
        EXPERIMENTS[args.config],
        cfg,
        data_root=args.data_root,
        manifest_path=args.manifest,
        stats_path=args.stats,
        run_dir=args.run_dir,
        device=device,
        max_windows=args.max_windows,
        export_init=args.export_init,
        load_init=args.load_init,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

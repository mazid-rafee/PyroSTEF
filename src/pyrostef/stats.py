"""Fit FirePred normalization statistics on the training windows of a manifest.

    python -m pyrostef.stats --data-root /data/ts-satfire --manifest windows.json --out fp_stats.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from pyrostef.data import compute_fp_stats, load_manifest, save_fp_stats


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compute FirePred normalization statistics")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ts", type=int, default=6, help="history length whose days are pooled")
    args = ap.parse_args(argv)

    manifest = load_manifest(args.manifest, args.data_root)
    mean, std, meta = compute_fp_stats(manifest.rows["train"], manifest.fires, ts=args.ts)
    path = save_fp_stats(args.out, mean, std, meta)
    print(f"wrote {path} ({meta['n_day_crops']} days from {meta['n_train_fires']} training fires)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

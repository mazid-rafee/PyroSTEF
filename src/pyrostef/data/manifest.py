"""Window manifest: which (fire, label index) pairs form train / val / test.

Manifest JSON::

    {
      "windows": [
        {"split": "train", "fire_id": "20778186", "label_idx": 7, "target_key": "..."},
        ...
      ],
      "eval_subsets": {"test18": ["<target_key>", ...]},      # optional, subsets of test
      "fires": {                                             # optional
        "20778186": {"fire_dir": "2020/20778186",
                     "day_files": ["VIIRS_Day/2020-08-01_VIIRS_Day.tif", ...]}
      },
      "pos_weight": 112.878                                  # optional
    }

``fire_dir`` is relative to the data root and ``day_files`` to ``fire_dir``
(absolute paths also work). ``label_idx`` indexes ``day_files``. Without a
``fires`` block, each fire is located as a folder named ``fire_id`` under the
data root, and its days are the sorted ``VIIRS_Day/*.tif`` files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

SPLITS = ("train", "val", "test")


@dataclass
class Manifest:
    rows: dict[str, list[dict]]
    fires: dict[str, dict]
    eval_subsets: dict[str, list[str]] = field(default_factory=dict)
    pos_weight: Optional[float] = None


def _discover_fire_dirs(data_root: Path, fire_ids: set[str]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for viirs_dir in data_root.rglob("VIIRS_Day"):
        fire_dir = viirs_dir.parent
        if viirs_dir.is_dir() and fire_dir.name in fire_ids and fire_dir.name not in found:
            found[fire_dir.name] = fire_dir
    missing = sorted(fire_ids - set(found))
    if missing:
        raise FileNotFoundError(f"{len(missing)} fires not found under {data_root}: {missing[:5]}")
    return found


def _resolve(base: Path, p: str) -> str:
    q = Path(p)
    return str(q if q.is_absolute() else base / q)


def load_manifest(path: Path, data_root: Path) -> Manifest:
    obj: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    data_root = Path(data_root)

    rows: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for w in obj["windows"]:
        split = w["split"]
        if split not in rows:
            raise ValueError(f"unknown split '{split}' (expected one of {SPLITS})")
        rows[split].append(
            {
                "fire_id": str(w["fire_id"]),
                "label_idx": int(w["label_idx"]),
                "target_key": str(w.get("target_key") or f"{split}|{w['fire_id']}|{w['label_idx']}"),
            }
        )

    fire_ids = {r["fire_id"] for split_rows in rows.values() for r in split_rows}
    fires: dict[str, dict] = {}
    listed = obj.get("fires") or {}
    for fid, info in listed.items():
        fire_dir = _resolve(data_root, info["fire_dir"])
        fires[str(fid)] = {
            "fire_dir": fire_dir,
            "day_files": [_resolve(Path(fire_dir), d) for d in info["day_files"]],
        }
    unlisted = fire_ids - set(fires)
    if unlisted:
        for fid, fire_dir in _discover_fire_dirs(data_root, unlisted).items():
            fires[fid] = {
                "fire_dir": str(fire_dir),
                "day_files": sorted(str(p) for p in (fire_dir / "VIIRS_Day").glob("*.tif")),
            }

    test_keys = {r["target_key"] for r in rows["test"]}
    subsets = {name: list(keys) for name, keys in (obj.get("eval_subsets") or {}).items()}
    for name, keys in subsets.items():
        extra = set(keys) - test_keys
        if extra:
            raise ValueError(f"eval subset '{name}' has {len(extra)} keys that are not test windows")

    manifest = Manifest(rows=rows, fires=fires, eval_subsets=subsets, pos_weight=obj.get("pos_weight"))
    check_disjoint(manifest)
    return manifest


def check_disjoint(manifest: Manifest) -> None:
    """Fail if any fire or target appears in more than one split."""
    fires = {s: {r["fire_id"] for r in manifest.rows[s]} for s in SPLITS}
    keys = {s: {r["target_key"] for r in manifest.rows[s]} for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            if fires[a] & fires[b]:
                raise ValueError(f"fires shared by {a} and {b}: {sorted(fires[a] & fires[b])[:5]}")
            if keys[a] & keys[b]:
                raise ValueError(f"target keys shared by {a} and {b}")

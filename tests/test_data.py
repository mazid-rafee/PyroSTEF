import json

import numpy as np
import pytest

from pyrostef.channels import CATEGORICAL_FP_SLOTS, FP_BAND_IDX
from pyrostef.data.augment import apply_geometric_aug, deg_to_unit_uv, remap_angle_field, unit_uv_to_deg
from pyrostef.data.manifest import load_manifest
from pyrostef.data.normalize import normalize_firepred, unique_history_days
from pyrostef.data.raster import GeoRef, align_firepred_to_viirs, center_crop


def test_angle_remaps():
    east = np.full((4, 4), 90.0, dtype=np.float32)
    assert np.allclose(remap_angle_field(east, hflip=True), 270.0, atol=1e-4)
    assert np.allclose(remap_angle_field(np.zeros((4, 4), np.float32), vflip=True), 180.0, atol=1e-4)
    assert np.allclose(remap_angle_field(east, rot90_k=1), 0.0, atol=1e-4)


def test_uv_roundtrip():
    for deg in range(0, 360, 45):
        u, v = deg_to_unit_uv(np.array([deg], dtype=np.float32))
        assert abs((unit_uv_to_deg(u, v)[0] - deg + 180) % 360 - 180) < 1e-3


def test_augmentation_rotates_directional_channels():
    x = np.zeros((27, 1, 16, 16), dtype=np.float32)
    x[11] = 90.0
    x[23] = 90.0
    x2, _, _ = apply_geometric_aug(x, np.zeros((16, 16), np.float32), hflip=True, vflip=False, rot90_k=0)
    assert np.allclose(x2[11], 270.0, atol=1e-3)
    assert np.allclose(x2[23], 270.0, atol=1e-3)
    assert np.allclose(x2[17], 0.0, atol=1e-3)


def test_normalize_clip_and_std_floor():
    fp = np.zeros((18, 4, 4), dtype=np.float32)
    fp[0] = 100.0
    out = normalize_firepred(fp, np.zeros(18, np.float32), np.full(18, 0.01, np.float32))
    assert np.allclose(out[0], 5.0)


def test_unique_history_days():
    rows = [{"fire_id": "1", "label_idx": 3}, {"fire_id": "1", "label_idx": 4}]
    fires = {"1": {"fire_dir": "/f/1", "day_files": [f"/f/1/d{i}.tif" for i in range(6)]}}
    days = sorted(d for _, d in unique_history_days(rows, fires, ts=2))
    assert days == ["/f/1/d1.tif", "/f/1/d2.tif", "/f/1/d3.tif"]


def test_center_crop():
    H, W, cs = 300, 300, 256
    lab = np.zeros((H, W), dtype=np.float32)
    lab[100, 100] = 1.0
    crop = center_crop(lab, cs, H, W)
    assert crop.shape == (cs, cs)
    assert crop[100 - (H - cs) // 2, 100 - (W - cs) // 2] == 1.0


def test_categorical_slot_is_land_cover():
    assert CATEGORICAL_FP_SLOTS == {FP_BAND_IDX.index(13)}


def test_align_firepred_resamples_coarser_grid():
    from rasterio.transform import from_origin

    viirs = GeoRef(crs="EPSG:4326", transform=from_origin(-120, 45, 0.01, 0.01), width=40, height=40)
    fp_ref = GeoRef(crs="EPSG:4326", transform=from_origin(-120, 45, 0.0133, 0.0133), width=30, height=30)
    fp = np.zeros((len(FP_BAND_IDX), 30, 30), dtype=np.float32)
    fp[:, 10:20, 10:20] = 5.0
    lc = FP_BAND_IDX.index(13)
    fp[lc] = 3.0
    fp[lc, 10:20, 10:20] = 7.0
    out = align_firepred_to_viirs(fp, fp_ref, viirs)
    assert out.shape == (len(FP_BAND_IDX), 40, 40)
    assert out[0].max() > 0
    assert set(np.unique(out[lc]).tolist()) <= {0.0, 3.0, 7.0}
    assert align_firepred_to_viirs(fp, fp_ref, fp_ref) is fp


def _write_manifest(tmp_path, windows, **extra):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"windows": windows, **extra}), encoding="utf-8")
    return path


def test_manifest_with_fires_block(tmp_path):
    windows = [
        {"split": "train", "fire_id": "1", "label_idx": 2, "target_key": "t1"},
        {"split": "val", "fire_id": "2", "label_idx": 2, "target_key": "v1"},
        {"split": "test", "fire_id": "3", "label_idx": 2, "target_key": "e1"},
    ]
    fires = {f: {"fire_dir": f"2021/{f}", "day_files": ["VIIRS_Day/a.tif", "VIIRS_Day/b.tif"]} for f in "123"}
    m = load_manifest(_write_manifest(tmp_path, windows, fires=fires, eval_subsets={"s": ["e1"]}), tmp_path)
    assert [len(m.rows[s]) for s in ("train", "val", "test")] == [1, 1, 1]
    assert m.fires["1"]["day_files"][0].endswith("a.tif")
    assert m.eval_subsets == {"s": ["e1"]}


def test_manifest_discovers_fires(tmp_path):
    for f in ("1", "2", "3"):
        d = tmp_path / "2021" / f / "VIIRS_Day"
        d.mkdir(parents=True)
        for day in ("2021-07-02", "2021-07-01"):
            (d / f"{day}_VIIRS_Day.tif").write_bytes(b"")
    windows = [{"split": s, "fire_id": f, "label_idx": 1} for s, f in (("train", "1"), ("val", "2"), ("test", "3"))]
    m = load_manifest(_write_manifest(tmp_path, windows), tmp_path)
    assert m.fires["1"]["day_files"][0].endswith("2021-07-01_VIIRS_Day.tif")


def test_manifest_rejects_shared_fire(tmp_path):
    windows = [
        {"split": "train", "fire_id": "1", "label_idx": 2},
        {"split": "test", "fire_id": "1", "label_idx": 3},
    ]
    fires = {"1": {"fire_dir": "1", "day_files": []}}
    with pytest.raises(ValueError):
        load_manifest(_write_manifest(tmp_path, windows, fires=fires), tmp_path)

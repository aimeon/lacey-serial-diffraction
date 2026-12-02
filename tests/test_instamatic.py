"""Tests for the threshold-only workflow (crystal_finder_from_instamatic.py).

These need only numpy/scipy/scikit-image/OpenCV, not TensorFlow.
"""
import numpy as np
import pytest
from PIL import Image

import crystal_finder_from_instamatic as cf
from conftest import make_image


def positions(crystals):
    return [(c.x, c.y) for c in crystals]


def near(point, target, tol=5):
    return abs(point[0] - target[0]) <= tol and abs(point[1] - target[1]) <= tol


# ---------------- helpers ----------------

def test_autoscale_scales_largest_side_to_maxdim():
    img = np.zeros((1024, 768))
    scaled, scale = cf.autoscale(img, maxdim=512)
    assert scale == pytest.approx(0.5)
    assert scaled.shape == (512, 384)


def test_autoscale_without_maxdim_returns_input():
    img = np.zeros((100, 50))
    scaled, scale = cf.autoscale(img, maxdim=None)
    assert scaled is img
    assert scale == 1.0


def test_whiten_gives_unit_std_and_keeps_constant_columns():
    obs = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]])
    w, std = cf.whiten(obs)
    assert np.std(w[:, 0]) == pytest.approx(1.0)
    assert std[1] == 1.0  # zero std replaced, so no division by zero
    np.testing.assert_allclose(w * std, obs)


def test_calibration_has_default_magnification():
    assert 25000 in cf.calibration["mag1"]["pixelsize"]


def test_csv_writers(tmp_path):
    crystals = [cf.CrystalPosition(1.234, 5.678, True, 1, 0.5, 42)]

    per_image = tmp_path / "one.csv"
    cf.write_per_image_csv(crystals, "img.png", per_image)
    lines = per_image.read_text().splitlines()
    assert lines == ["x_px,y_px,isolated,n_clusters,area_um2,area_px", "1.23,5.68,1,1,0.500000,42"]

    master = tmp_path / "master.csv"
    cf.append_to_master_csv(crystals, "a.png", master)
    cf.append_to_master_csv(crystals, "b.png", master)
    lines = master.read_text().splitlines()
    assert lines[0] == cf.HEADER.strip()
    assert len(lines) == 3  # header written once
    assert lines[1].startswith("a.png,") and lines[2].startswith("b.png,")


# ---------------- detection ----------------

def test_find_crystals_locates_each_blob(two_blob_image):
    crystals = cf.find_crystals(two_blob_image, 25000)
    assert len(crystals) == 2
    found = positions(crystals)
    assert any(near(p, (150, 150)) for p in found)
    assert any(near(p, (350, 380)) for p in found)
    assert all(c.isolated and c.n_clusters == 1 for c in crystals)


def test_find_crystals_on_blank_image_finds_nothing():
    blank = np.full((512, 512), 200, dtype=np.uint8)
    assert cf.find_crystals(blank, 25000) == []


def test_find_crystals_returns_original_image_coordinates():
    # 1024 px image is scaled to 512 internally; positions must come back in 1024 px units
    img = make_image(shape=(1024, 1024), blobs=((300, 700),), radius=40)
    crystals = cf.find_crystals(img, 25000)
    assert len(crystals) == 1
    assert near(positions(crystals)[0], (300, 700), tol=8)


def test_small_spread_splits_a_blob_into_several_targets(two_blob_image):
    crystals = cf.find_crystals(two_blob_image, 25000, spread=1e-4)
    assert len(crystals) > 2
    assert all(not c.isolated and c.n_clusters > 1 for c in crystals)
    # every target lies on one of the two blobs
    for x, y in positions(crystals):
        assert near((x, y), (150, 150), tol=25) or near((x, y), (350, 380), tol=25)


def test_return_mask_marks_blobs(two_blob_image):
    crystals, seg = cf.find_crystals(two_blob_image, 25000, return_mask=True)
    assert seg.shape == two_blob_image.shape
    assert seg[150, 150] > 0 and seg[350, 380] > 0
    assert seg[10, 10] <= 0


def test_main_reads_file_and_returns_image_and_mask(tmp_path, two_blob_image):
    path = tmp_path / "blobs.png"
    Image.fromarray(two_blob_image).save(path)

    crystals, result, mask = cf.main(str(path), plot=True, img_return=True, return_mask=True)

    assert len(crystals) == 2
    assert result.ndim == 3 and result.shape[2] in (3, 4)
    assert mask.shape == (512, 512)


def test_main_writes_debug_steps(tmp_path, two_blob_image):
    path = tmp_path / "blobs.png"
    Image.fromarray(two_blob_image).save(path)
    debug_dir = tmp_path / "debug"

    cf.main(str(path), plot=False, img_return=False, debug_dir=debug_dir)

    written = {p.name for p in debug_dir.iterdir()}
    assert "01_original.png" in written
    assert "13_final_result.png" in written


def test_main_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        cf.main(str(tmp_path / "missing.png"))

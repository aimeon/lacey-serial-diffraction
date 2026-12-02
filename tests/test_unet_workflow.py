"""Tests for the U-Net workflow helpers (find_grid_unet.py, crystal_finder_inst_and_unet.py).

The scripts import TensorFlow, so these tests are skipped when it is not
installed. The trained model is never loaded: a FakeModel stands in for it.
"""
import numpy as np
import pytest

pytest.importorskip("tensorflow")

import crystal_finder_inst_and_unet as unet_wf  # noqa: E402
import find_grid_unet  # noqa: E402
from conftest import FakeModel  # noqa: E402


# ---------------- patch-wise prediction ----------------

@pytest.mark.parametrize("value, expected", [(0.9, 1), (0.1, 0)])
def test_prediction_thresholds_and_covers_whole_image(value, expected):
    model = FakeModel(value)
    img = np.random.default_rng(0).random((512, 512))

    mask = find_grid_unet.prediction(model, img, 256)

    assert mask.shape == img.shape
    assert np.all(mask == expected)
    assert model.calls == 4  # 512x512 image -> four 256x256 patches


# ---------------- metrics ----------------

def test_iou_and_recall_partial_overlap():
    pred = np.zeros((4, 4), bool)
    ref = np.zeros((4, 4), bool)
    pred[0, :2] = True        # 2 px
    ref[0, 1:4] = True        # 3 px, 1 px shared
    iou, recall = unet_wf.iou_and_recall(pred, ref)
    assert iou == pytest.approx(1 / 4)
    assert recall == pytest.approx(1 / 3)


def test_iou_and_recall_both_empty_is_perfect():
    empty = np.zeros((4, 4), bool)
    assert unet_wf.iou_and_recall(empty, empty) == (1.0, 1.0)


def test_iou_and_recall_accepts_channel_axis():
    pred = np.ones((4, 4, 1))
    ref = np.ones((4, 4), bool)
    assert unet_wf.iou_and_recall(pred, ref) == (1.0, 1.0)


def test_iou_and_recall_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        unet_wf.iou_and_recall(np.zeros((4, 4)), np.zeros((5, 5)))


def test_load_ref_mask_resizes_and_binarises(tmp_path):
    import cv2

    ref = np.zeros((100, 100), np.uint8)
    ref[:50] = 255
    path = tmp_path / "ref.png"
    cv2.imwrite(str(path), ref)

    mask = unet_wf._load_ref_mask(str(path), target_shape=(512, 512))

    assert mask.shape == (512, 512) and mask.dtype == bool
    assert mask[0, 0] and not mask[-1, -1]


# ---------------- output file helpers ----------------

def test_find_reference_mask_tries_extensions(tmp_path):
    (tmp_path / "img_01.tif").write_bytes(b"")
    assert unet_wf.find_reference_mask(tmp_path, "img_01") == tmp_path / "img_01.tif"
    assert unet_wf.find_reference_mask(tmp_path, "img_02") is None


def test_get_unique_result_path_does_not_overwrite(tmp_path):
    first = unet_wf.get_unique_result_path(tmp_path, "img")
    first.write_bytes(b"")
    second = unet_wf.get_unique_result_path(tmp_path, "img")
    assert first.name == "img_inst_unet_after_random_walk_1.png"
    assert second.name == "img_inst_unet_after_random_walk_2.png"


# ---------------- carbon masking ----------------

def test_segment_crystals_keeps_blobs_when_no_carbon(monkeypatch, two_blob_image):
    monkeypatch.setattr(unet_wf, "model", FakeModel(0.0))
    img = two_blob_image.astype(float)

    arr, seg, mask = unet_wf.segment_crystals(img)

    assert not mask.any()
    assert seg[150, 150] > 0 and seg[350, 380] > 0


def test_segment_crystals_removes_everything_under_carbon(monkeypatch, two_blob_image):
    monkeypatch.setattr(unet_wf, "model", FakeModel(1.0))
    img = two_blob_image.astype(float)

    arr, seg, mask = unet_wf.segment_crystals(img)

    assert mask.all()
    assert not arr.any()  # every candidate lies on predicted carbon

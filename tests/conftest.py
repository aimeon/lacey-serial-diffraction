"""Shared test setup: make the scripts in src/ importable and provide synthetic images."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no windows during tests

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))


def make_image(shape=(512, 512), blobs=((150, 150), (350, 380)), radius=20,
               background=200, foreground=40):
    """Bright background with dark round 'crystals' centred at (row, col)."""
    img = np.full(shape, background, dtype=np.uint8)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for cy, cx in blobs:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2] = foreground
    return img


@pytest.fixture
def two_blob_image():
    return make_image()


class FakeModel:
    """Stands in for the Keras U-Net: predicts a constant carbon probability."""

    def __init__(self, value=0.0):
        self.value = value
        self.calls = 0

    def predict(self, x, **kwargs):
        self.calls += 1
        return np.full(x.shape, self.value, dtype=np.float32)

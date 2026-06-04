"""Unit tests for scripts_2/preprocess.py"""

import numpy as np
import torch
import pytest

from preprocess import letterbox_image, inp_to_image


# ---------------------------------------------------------------------------
# letterbox_image
# ---------------------------------------------------------------------------

class TestLetterboxImage:
    def test_output_dimensions_match_target(self):
        img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        result = letterbox_image(img, (416, 416))
        assert result.shape == (416, 416, 3)

    def test_square_image_fills_canvas(self):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = letterbox_image(img, (200, 200))
        assert result.shape == (200, 200, 3)

    def test_padding_value(self):
        # For a non-square image, padding areas should be 128.
        # A wide landscape image leaves vertical padding.
        img = np.zeros((100, 400, 3), dtype=np.uint8)
        result = letterbox_image(img, (416, 416))
        # Top row is padding (image is placed in center vertically)
        assert result[0, 0, 0] == 128

    def test_landscape_image(self):
        img = np.random.randint(0, 255, (100, 400, 3), dtype=np.uint8)
        result = letterbox_image(img, (416, 416))
        assert result.shape == (416, 416, 3)

    def test_portrait_image(self):
        img = np.random.randint(0, 255, (400, 100, 3), dtype=np.uint8)
        result = letterbox_image(img, (416, 416))
        assert result.shape == (416, 416, 3)


# ---------------------------------------------------------------------------
# inp_to_image
# ---------------------------------------------------------------------------

class TestInpToImage:
    def test_round_trip_shape(self):
        # Simulate the tensor format: (1, C, H, W) float in [0,1]
        h, w = 100, 120
        tensor = torch.rand(1, 3, h, w)
        result = inp_to_image(tensor)
        assert result.shape == (h, w, 3)

    def test_pixel_range(self):
        tensor = torch.rand(1, 3, 50, 50)
        result = inp_to_image(tensor)
        assert result.max() <= 255.0
        assert result.min() >= 0.0

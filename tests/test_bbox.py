"""Unit tests for scripts_2/bbox.py"""

import torch
import numpy as np
import pytest

from bbox import (
    confidence_filter,
    get_abs_coord,
    sanity_fix,
    bbox_iou,
)


# ---------------------------------------------------------------------------
# confidence_filter
# ---------------------------------------------------------------------------

class TestConfidenceFilter:
    def test_filters_below_threshold(self):
        # shape: (1, 3, 6)  – 3 detections with 6 attrs, objectness at idx 4
        result = torch.zeros(1, 3, 6)
        result[0, 0, 4] = 0.9  # above threshold
        result[0, 1, 4] = 0.3  # below threshold
        result[0, 2, 4] = 0.6  # above threshold

        filtered = confidence_filter(result, 0.5)
        # Row 1 should be zeroed out
        assert filtered[0, 1].sum().item() == 0.0
        # Rows 0 and 2 should be non-zero
        assert filtered[0, 0, 4].item() == pytest.approx(0.9, abs=1e-5)
        assert filtered[0, 2, 4].item() == pytest.approx(0.6, abs=1e-5)

    def test_all_above_threshold(self):
        result = torch.ones(1, 2, 6)
        result[0, :, 4] = 0.8
        filtered = confidence_filter(result, 0.5)
        assert (filtered == result).all()

    def test_all_below_threshold(self):
        result = torch.ones(1, 2, 6)
        result[0, :, 4] = 0.1
        filtered = confidence_filter(result, 0.5)
        assert filtered.sum().item() == 0.0


# ---------------------------------------------------------------------------
# get_abs_coord
# ---------------------------------------------------------------------------

class TestGetAbsCoord:
    def test_basic_conversion(self):
        # center_x, center_y, w, h = 100, 100, 40, 60
        box = [100.0, 100.0, 40.0, 60.0]
        x1, y1, x2, y2 = get_abs_coord(box)
        assert x1 == pytest.approx(100 - 20 - 1)
        assert y1 == pytest.approx(100 - 30 - 1)
        assert x2 == pytest.approx(100 + 20 - 1)
        assert y2 == pytest.approx(100 + 30 - 1)

    def test_negative_dims_made_positive(self):
        box = [50.0, 50.0, -20.0, -30.0]
        x1, y1, x2, y2 = get_abs_coord(box)
        assert x1 == pytest.approx(50 - 10 - 1)
        assert y1 == pytest.approx(50 - 15 - 1)


# ---------------------------------------------------------------------------
# sanity_fix
# ---------------------------------------------------------------------------

class TestSanityFix:
    def test_already_ordered(self):
        box = [10, 20, 30, 40]
        assert sanity_fix(box) == [10, 20, 30, 40]

    def test_x_swapped(self):
        box = [30, 20, 10, 40]
        fixed = sanity_fix(box)
        assert fixed[0] <= fixed[2]

    def test_y_swapped(self):
        box = [10, 40, 30, 20]
        fixed = sanity_fix(box)
        assert fixed[1] <= fixed[3]

    def test_both_swapped(self):
        box = [30, 40, 10, 20]
        fixed = sanity_fix(box)
        assert fixed[0] <= fixed[2]
        assert fixed[1] <= fixed[3]


# ---------------------------------------------------------------------------
# bbox_iou
# ---------------------------------------------------------------------------

class TestBboxIou:
    def test_identical_boxes(self):
        box = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        iou = bbox_iou(box, box)
        assert iou.item() == pytest.approx(1.0, abs=1e-4)

    def test_no_overlap(self):
        box1 = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        box2 = torch.tensor([[20.0, 20.0, 30.0, 30.0]])
        iou = bbox_iou(box1, box2)
        assert iou.item() == pytest.approx(0.0, abs=1e-4)

    def test_partial_overlap(self):
        box1 = torch.tensor([[0.0, 0.0, 20.0, 20.0]])
        box2 = torch.tensor([[10.0, 10.0, 30.0, 30.0]])
        iou = bbox_iou(box1, box2)
        # Intersection: 11*11 = 121 (with +1 convention in the code)
        # Each box area: 21*21 = 441
        # Union: 441+441-121 = 761
        expected = 121.0 / 761.0
        assert iou.item() == pytest.approx(expected, abs=1e-3)

    def test_multiple_boxes(self):
        box1 = torch.tensor([
            [0.0, 0.0, 10.0, 10.0],
            [0.0, 0.0, 10.0, 10.0],
        ])
        box2 = torch.tensor([
            [0.0, 0.0, 10.0, 10.0],
            [100.0, 100.0, 110.0, 110.0],
        ])
        ious = bbox_iou(box1, box2)
        assert ious[0].item() == pytest.approx(1.0, abs=1e-4)
        assert ious[1].item() == pytest.approx(0.0, abs=1e-4)

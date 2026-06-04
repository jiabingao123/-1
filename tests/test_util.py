"""Unit tests for scripts_2/util.py"""

import os
import tempfile

import torch
import numpy as np
import pytest

from util import (
    convert2cpu,
    load_classes,
    unique,
    get_im_dim,
    predict_transform,
)


# ---------------------------------------------------------------------------
# convert2cpu
# ---------------------------------------------------------------------------

class TestConvert2Cpu:
    def test_cpu_tensor_unchanged(self):
        t = torch.FloatTensor([1.0, 2.0, 3.0])
        result = convert2cpu(t)
        assert result.device.type == "cpu"
        assert torch.allclose(t, result)

    def test_preserves_shape(self):
        t = torch.randn(3, 4)
        result = convert2cpu(t)
        assert result.shape == (3, 4)


# ---------------------------------------------------------------------------
# load_classes
# ---------------------------------------------------------------------------

class TestLoadClasses:
    def test_loads_names(self, tmp_path):
        names_file = tmp_path / "classes.names"
        names_file.write_text("person\ncar\nbicycle\n")
        result = load_classes(str(names_file))
        assert result == ["person", "car", "bicycle"]

    def test_single_newline_file(self, tmp_path):
        names_file = tmp_path / "empty.names"
        names_file.write_text("\n")
        result = load_classes(str(names_file))
        # The implementation splits on newline and drops the last element
        assert result == [""]


# ---------------------------------------------------------------------------
# unique
# ---------------------------------------------------------------------------

class TestUnique:
    def test_removes_duplicates(self):
        t = torch.tensor([1, 2, 2, 3, 3, 3])
        result = unique(t)
        assert sorted(result.tolist()) == [1, 2, 3]

    def test_single_element(self):
        t = torch.tensor([5])
        result = unique(t)
        assert result.tolist() == [5]

    def test_already_unique(self):
        t = torch.tensor([1, 2, 3, 4])
        result = unique(t)
        assert sorted(result.tolist()) == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# get_im_dim
# ---------------------------------------------------------------------------

class TestGetImDim:
    def test_returns_width_height(self, tmp_path):
        import cv2
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        path = str(tmp_path / "test.png")
        cv2.imwrite(path, img)
        w, h = get_im_dim(path)
        assert w == 200
        assert h == 100


# ---------------------------------------------------------------------------
# predict_transform
# ---------------------------------------------------------------------------

class TestPredictTransform:
    def test_output_shape(self):
        # Simulate a YOLO feature map of grid 13x13 with 3 anchors, 80 classes
        batch = 1
        num_classes = 80
        bbox_attrs = 5 + num_classes
        num_anchors = 3
        grid = 13
        inp_dim = grid * 32  # = 416

        prediction = torch.randn(batch, bbox_attrs * num_anchors, grid, grid)
        anchors = [(10, 13), (16, 30), (33, 23)]

        result = predict_transform(prediction, inp_dim, anchors, num_classes, CUDA=False)
        # Expected shape: (batch, grid*grid*num_anchors, bbox_attrs)
        assert result.shape == (batch, grid * grid * num_anchors, bbox_attrs)

    def test_sigmoid_applied_to_objectness(self):
        batch = 1
        num_classes = 80
        bbox_attrs = 5 + num_classes
        num_anchors = 3
        grid = 13
        inp_dim = grid * 32

        prediction = torch.randn(batch, bbox_attrs * num_anchors, grid, grid)
        anchors = [(10, 13), (16, 30), (33, 23)]

        result = predict_transform(prediction, inp_dim, anchors, num_classes, CUDA=False)
        # Objectness (col 4) should have sigmoid applied -> values in (0,1)
        assert result[:, :, 4].min().item() >= 0.0
        assert result[:, :, 4].max().item() <= 1.0
        # Class scores (cols 5+) should also have sigmoid applied -> (0,1)
        assert result[:, :, 5:].min().item() >= 0.0
        assert result[:, :, 5:].max().item() <= 1.0

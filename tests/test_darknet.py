"""Unit tests for scripts_2/darknet.py – parse_cfg and helper layers."""

import os
import tempfile

import pytest

from darknet import parse_cfg, MaxPoolStride1, EmptyLayer, Upsample, ReOrgLayer
import torch


# ---------------------------------------------------------------------------
# parse_cfg
# ---------------------------------------------------------------------------

class TestParseCfg:
    def _write_cfg(self, tmp_path, content):
        path = tmp_path / "test.cfg"
        path.write_text(content)
        return str(path)

    def test_single_net_block(self, tmp_path):
        cfg = self._write_cfg(tmp_path, "[net]\nbatch=64\nsubdivisions=16\n")
        blocks = parse_cfg(cfg)
        assert len(blocks) == 1
        assert blocks[0]["type"] == "net"
        assert blocks[0]["batch"] == "64"
        assert blocks[0]["subdivisions"] == "16"

    def test_multiple_blocks(self, tmp_path):
        cfg_text = (
            "[net]\nbatch=1\n\n"
            "[convolutional]\nfilters=32\nsize=3\nstride=1\npad=1\nactivation=leaky\n\n"
            "[shortcut]\nfrom=-3\nactivation=linear\n"
        )
        cfg = self._write_cfg(tmp_path, cfg_text)
        blocks = parse_cfg(cfg)
        assert len(blocks) == 3
        assert blocks[0]["type"] == "net"
        assert blocks[1]["type"] == "convolutional"
        assert blocks[1]["filters"] == "32"
        assert blocks[2]["type"] == "shortcut"

    def test_comments_and_empty_lines_ignored(self, tmp_path):
        cfg_text = "# comment\n\n[net]\nbatch=1\n# another comment\n"
        cfg = self._write_cfg(tmp_path, cfg_text)
        blocks = parse_cfg(cfg)
        assert len(blocks) == 1
        assert "comment" not in blocks[0]


# ---------------------------------------------------------------------------
# MaxPoolStride1
# ---------------------------------------------------------------------------

class TestMaxPoolStride1:
    def test_output_shape(self):
        layer = MaxPoolStride1(kernel_size=2)
        x = torch.randn(1, 3, 10, 10)
        out = layer(x)
        # With kernel=2, pad=1, stride=1 in nn.MaxPool2d, output = input
        assert out.shape[2] == x.shape[2]
        assert out.shape[3] == x.shape[3]


# ---------------------------------------------------------------------------
# EmptyLayer
# ---------------------------------------------------------------------------

class TestEmptyLayer:
    def test_instantiation(self):
        layer = EmptyLayer()
        assert layer is not None


# ---------------------------------------------------------------------------
# Upsample
# ---------------------------------------------------------------------------

class TestUpsample:
    def test_doubles_spatial_dims(self):
        layer = Upsample(stride=2)
        x = torch.randn(1, 3, 8, 8)
        out = layer(x)
        assert out.shape == (1, 3, 16, 16)

    def test_triple_stride(self):
        layer = Upsample(stride=3)
        x = torch.randn(1, 1, 4, 4)
        out = layer(x)
        assert out.shape == (1, 1, 12, 12)


# ---------------------------------------------------------------------------
# ReOrgLayer
# ---------------------------------------------------------------------------

class TestReOrgLayer:
    def test_output_shape(self):
        layer = ReOrgLayer(stride=2)
        x = torch.randn(1, 3, 8, 8)
        out = layer(x)
        # channels * stride^2, spatial / stride
        assert out.shape == (1, 3 * 4, 4, 4)

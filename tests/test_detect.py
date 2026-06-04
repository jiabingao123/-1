"""Unit tests for scripts_2/detect.py"""

import numpy as np
import cv2
import pytest

from detect import (
    traffic_color_detect,
    detect_people_if_violation,
    detect_motor_if_in_ROI,
    get_motor_poisition,
    detect_people_with_motor,
    detect_color,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _solid_bgr_image(bgr_tuple, h=50, w=50):
    """Create a solid-color BGR image."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = bgr_tuple
    return img


# ---------------------------------------------------------------------------
# traffic_color_detect
# ---------------------------------------------------------------------------

class TestTrafficColorDetect:
    def test_detects_red(self):
        # Pure red in BGR is (0, 0, 255)
        # In HSV the hue wraps around 0; create a clearly-red image.
        img = _solid_bgr_image((0, 0, 200))
        assert traffic_color_detect(img) == "red"

    def test_detects_green(self):
        # Pure green in BGR is (0, 255, 0) -> HSV hue ~60
        img = _solid_bgr_image((0, 200, 0))
        assert traffic_color_detect(img) == "green"

    def test_mostly_red_with_noise(self):
        img = _solid_bgr_image((0, 0, 200), h=100, w=100)
        # Add a small green patch
        img[0:10, 0:10] = (0, 200, 0)
        assert traffic_color_detect(img) == "red"


# ---------------------------------------------------------------------------
# detect_people_if_violation
# ---------------------------------------------------------------------------

class TestDetectPeopleIfViolation:
    """ROI crosswalk: x1=100, y1=450, x2=1870, y2=700"""

    def test_inside_crosswalk_returns_true(self):
        assert detect_people_if_violation([500, 600]) is True

    def test_outside_crosswalk_left(self):
        # x < 100 -> outside
        result = detect_people_if_violation([50, 600])
        assert result is None or result is False

    def test_outside_crosswalk_top(self):
        # y < 450 -> outside
        result = detect_people_if_violation([500, 100])
        assert result is None or result is False

    def test_boundary_exact(self):
        # On the boundary itself (100, 450) – not strictly inside
        result = detect_people_if_violation([100, 450])
        assert result is None or result is False


# ---------------------------------------------------------------------------
# detect_motor_if_in_ROI  (same logic as detect_people_if_violation)
# ---------------------------------------------------------------------------

class TestDetectMotorIfInROI:
    def test_inside_roi(self):
        assert detect_motor_if_in_ROI([500, 600]) is True

    def test_outside_roi(self):
        result = detect_motor_if_in_ROI([50, 600])
        assert result is None or result is False


# ---------------------------------------------------------------------------
# get_motor_poisition
# ---------------------------------------------------------------------------

class TestGetMotorPosition:
    def test_returns_centers_for_class_3_in_roi(self):
        # output row: [batch, x1, y1, x2, y2, conf, cls_conf, cls]
        # class 3 = motorbike; position [3]=x2, [4]=y2 must be inside ROI
        outputs = np.array([
            [0, 200, 500, 400, 600, 0.9, 0.9, 3],  # class 3, in ROI
            [0, 200, 500, 400, 600, 0.9, 0.9, 2],  # class 2, skip
        ], dtype=np.float32)
        centers = get_motor_poisition(outputs)
        assert len(centers) == 1
        cx = int(200 + (400 - 200) / 2)
        cy = int(500 + (600 - 500) / 2)
        assert centers[0] == (cx, cy)

    def test_empty_outputs(self):
        outputs = np.empty((0, 8), dtype=np.float32)
        assert get_motor_poisition(outputs) == []

    def test_class_3_outside_roi(self):
        outputs = np.array([
            [0, 10, 10, 50, 50, 0.9, 0.9, 3],  # outside ROI
        ], dtype=np.float32)
        assert get_motor_poisition(outputs) == []


# ---------------------------------------------------------------------------
# detect_people_with_motor
# ---------------------------------------------------------------------------

class TestDetectPeopleWithMotor:
    def test_person_near_motor(self):
        motors_center = [(300, 500)]
        assert detect_people_with_motor(305, motors_center) is True

    def test_person_far_from_motor(self):
        motors_center = [(300, 500)]
        assert detect_people_with_motor(500, motors_center) is False

    def test_no_motors(self):
        assert detect_people_with_motor(300, []) is False


# ---------------------------------------------------------------------------
# detect_color  (car color – black/gray/white)
# ---------------------------------------------------------------------------

class TestDetectColor:
    def test_black_image(self):
        img = _solid_bgr_image((10, 10, 10))
        assert detect_color(img) == "\u9ed1\u8272"  # "黑色"

    def test_white_image(self):
        # Need pixel variation so np.unique produces distinct counts.
        img = np.full((50, 50, 3), 250, dtype=np.uint8)
        img[0:25, :] = 255
        assert detect_color(img) == "\u767d\u8272"  # "白色"

    def test_gray_image(self):
        # Need pixel variation so np.unique produces distinct counts.
        img = np.full((50, 50, 3), 120, dtype=np.uint8)
        img[0:25, :] = 140
        assert detect_color(img) == "\u7070\u8272"  # "灰色"

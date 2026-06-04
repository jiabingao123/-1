"""Unit tests for scripts_2/video_demo.py – pure-logic helpers."""

import sys
import importlib
import numpy as np
import torch
import pytest

# video_demo.py calls sys.path.remove('/opt/ros/...') at import time, which
# raises ValueError in environments without ROS.  We guard the import.
_ros_path = "/opt/ros/kinetic/lib/python2.7/dist-packages"
_added = False
if _ros_path not in sys.path:
    sys.path.append(_ros_path)
    _added = True

from video_demo import classNum_detect, traffic_light_detect  # noqa: E402

if _added and _ros_path in sys.path:
    sys.path.remove(_ros_path)


# ---------------------------------------------------------------------------
# classNum_detect
# ---------------------------------------------------------------------------

class TestClassNumDetect:
    def _make_output(self, classes):
        """Build a minimal output tensor with given class IDs in last col."""
        n = len(classes)
        # 8 columns: batch, x1, y1, x2, y2, conf, cls_conf, cls
        x = torch.zeros(n, 8)
        for i, cls in enumerate(classes):
            x[i, -1] = cls
        return x

    def test_counts_people_cars_motors(self):
        # class 0 = person, 2 = car, 9 = motor (traffic light in this context)
        output = self._make_output([0, 0, 2, 9, 0, 2])
        people, cars, motors = classNum_detect(output)
        assert people == 3
        assert cars == 2
        assert motors == 1

    def test_empty_output(self):
        output = torch.zeros(0, 8)
        people, cars, motors = classNum_detect(output)
        assert people == 0
        assert cars == 0
        assert motors == 0

    def test_no_matching_classes(self):
        output = self._make_output([5, 7, 11])
        people, cars, motors = classNum_detect(output)
        assert people == 0
        assert cars == 0
        assert motors == 0


# ---------------------------------------------------------------------------
# traffic_light_detect
# ---------------------------------------------------------------------------

class TestTrafficLightDetect:
    def _make_detection(self, cls, x1, y1, x2, y2):
        """Row format: [batch, x1, y1, x2, y2, conf, cls_conf, cls]"""
        return torch.tensor([[0, x1, y1, x2, y2, 0.9, 0.9, cls]], dtype=torch.float32)

    def test_returns_unknown_when_no_traffic_light(self):
        x = self._make_detection(cls=0, x1=10, y1=10, x2=50, y2=50)
        # Need a dummy image large enough
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        assert traffic_light_detect(x, img) == "unknown"

    def test_returns_green_for_green_light(self):
        # cls=9 is traffic light; create a green ROI region in the image
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        # Fill the ROI [x1:x2, y1:y2] with green (BGR)
        img[10:50, 10:50] = (0, 200, 0)
        x = self._make_detection(cls=9, x1=10, y1=10, x2=50, y2=50)
        assert traffic_light_detect(x, img) == "green"

    def test_returns_red_for_red_light(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[10:50, 10:50] = (0, 0, 200)  # red in BGR
        x = self._make_detection(cls=9, x1=10, y1=10, x2=50, y2=50)
        assert traffic_light_detect(x, img) == "red"

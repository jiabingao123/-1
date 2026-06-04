import cv2
import numpy as np


def detect_dominant_color(img, threshold_ranges, color_names):
	"""Generic HSV-based dominant-color detector.

	``threshold_ranges`` is a list of ``[lower_hsv, upper_hsv]`` pairs and
	``color_names`` is the parallel list of human-readable labels.  The
	function converts *img* to HSV, builds a mask for each range, counts
	unique non-zero pixel values and returns the label whose mask yields the
	most unique values.
	"""
	hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

	masks = [cv2.inRange(hsv, lo, hi) for lo, hi in threshold_ranges]

	unique_counts = []
	for mask in masks:
		res = cv2.bitwise_and(img, img, mask=mask)
		unique_counts.append(np.unique(res).shape[0])

	return color_names[unique_counts.index(max(unique_counts))]


# ---- pre-built threshold sets used by the original code ----

_TRAFFIC_THRESHOLDS = [
	[np.array([0, 43, 46]),   np.array([10, 255, 255])],   # red
	[np.array([35, 43, 46]),  np.array([99, 255, 255])],   # green
]
_TRAFFIC_COLORS = ["red", "green"]

_CAR_THRESHOLDS = [
	[np.array([0, 0, 0]),     np.array([180, 255, 80])],   # black
	[np.array([0, 0, 81]),    np.array([180, 43, 180])],    # gray
	[np.array([0, 0, 181]),   np.array([180, 30, 255])],    # white
]
_CAR_COLORS = ["\u9ed1\u8272", "\u7070\u8272", "\u767d\u8272"]   # 黑色, 灰色, 白色


def traffic_color_detect(img):
	"""Detect whether a traffic-light ROI is *red* or *green*."""
	return detect_dominant_color(img, _TRAFFIC_THRESHOLDS, _TRAFFIC_COLORS)


def detect_color(img):
	"""Detect whether a car ROI is black, gray or white."""
	return detect_dominant_color(img, _CAR_THRESHOLDS, _CAR_COLORS)


def detect_car_color(output, plate_frame, plate_center):
	"""Return the colour label of the car that contains *plate_center*."""
	for x in output:
		c1 = tuple(x[1:3].int())
		c2 = tuple(x[3:5].int())
		cls = int(x[-1])
		if cls == 2:
			if int(c1[0]) < plate_center[0] and int(c2[0]) > plate_center[0]:
				car_roi_img = plate_frame[int(x[2]):int(x[4]), int(x[1]):int(x[3])]
				return detect_color(car_roi_img)
	return "white"

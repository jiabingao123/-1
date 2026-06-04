#coding=utf-8
"""Shared license-plate recognition utilities.

The three copies (PlateRecognition/, scripts/, scripts_2/) differed only
in model file paths.  This module accepts paths as parameters with
sensible defaults.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import cv2
import numpy as np
import time
from PIL import ImageFont, Image, ImageDraw

import HyperLPRLite as pr

_SHARED_DIR = _os.path.dirname(_os.path.abspath(__file__))
_PROJECT_ROOT = _os.path.dirname(_SHARED_DIR)
_DEFAULT_FONT = _os.path.join(_PROJECT_ROOT, "PlateRecognition", "Font", "platech.ttf")
_DEFAULT_CASCADE = _os.path.join(_PROJECT_ROOT, "PlateRecognition", "model", "cascade.xml")
_DEFAULT_FINEMAPPING = _os.path.join(_PROJECT_ROOT, "PlateRecognition", "model", "model12.h5")
_DEFAULT_OCR = _os.path.join(_PROJECT_ROOT, "PlateRecognition", "model", "ocr_plate_all_gru.h5")

fontC = ImageFont.truetype(_DEFAULT_FONT, 14, 0)


def _build_model(cascade=None, finemapping=None, ocr=None):
	return pr.LPR(
		cascade or _DEFAULT_CASCADE,
		finemapping or _DEFAULT_FINEMAPPING,
		ocr or _DEFAULT_OCR,
	)


def recognize_plate(image, smallest_confidence=0.7,
					cascade=None, finemapping=None, ocr=None):
	"""Return all plates found in *image* above *smallest_confidence*."""
	model = _build_model(cascade, finemapping, ocr)
	return_all_plate = []
	for pstr, confidence, rect in model.SimpleRecognizePlateByE2E(image):
		if confidence > smallest_confidence:
			return_all_plate.append([pstr, confidence, rect])
	return return_all_plate


def SpeedTest(image_path, cascade=None, finemapping=None, ocr=None):
	grr = cv2.imread(image_path)
	model = _build_model(cascade, finemapping, ocr)
	model.SimpleRecognizePlateByE2E(grr)
	t0 = time.time()
	for _ in range(20):
		model.SimpleRecognizePlateByE2E(grr)
	t = (time.time() - t0) / 20.0
	print("图片size:" + str(grr.shape[1]) + "x" + str(grr.shape[0])
		  + " 需要 " + str(round(t * 1000, 2)) + "ms")


def drawRectBox(image, rect, addText):
	cv2.rectangle(image, (int(rect[0]), int(rect[1])),
				  (int(rect[0] + rect[2]), int(rect[1] + rect[3])),
				  (0, 0, 255), 2, cv2.LINE_AA)
	cv2.rectangle(image, (int(rect[0] - 1), int(rect[1]) - 16),
				  (int(rect[0] + 115), int(rect[1])),
				  (0, 0, 255), -1, cv2.LINE_AA)
	img = Image.fromarray(image)
	draw = ImageDraw.Draw(img)
	draw.text((int(rect[0] + 1), int(rect[1] - 16)),
			  addText, (255, 255, 255), font=fontC)
	imagex = np.array(img)
	return imagex


def visual_draw_position(grr, cascade=None, finemapping=None, ocr=None):
	model = _build_model(cascade, finemapping, ocr)
	for pstr, confidence, rect in model.SimpleRecognizePlateByE2E(grr):
		if confidence > 0.7:
			grr = drawRectBox(grr, rect, pstr + " " + str(round(confidence, 3)))
			print("车牌号:")
			print(pstr)
			print("置信度")
			print(confidence)
	return grr

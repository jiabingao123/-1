"""Shared YOLO-based video detection utilities.

``target_detect`` and ``target_detect_2`` previously duplicated 90 %+ of
their code.  They now share a common ``_run_detection`` helper.
"""
from __future__ import division

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import torch
from torch.autograd import Variable
import numpy as np
import cv2
import random
import pickle as pkl
import argparse

from util import load_classes, write_results
from darknet import Darknet
from preprocess import letterbox_image
from color_detection import traffic_color_detect
from roi_detection import (
	is_in_roi as detect_people_if_violation,
	detect_people_with_motor,
	get_motor_poisition,
)


def get_test_input(input_dim, CUDA):
	img = cv2.imread("../dog-cycle-car.png")
	img = cv2.resize(img, (input_dim, input_dim))
	img_ = img[:, :, ::-1].transpose((2, 0, 1))
	img_ = img_[np.newaxis, :, :, :] / 255.0
	img_ = torch.from_numpy(img_).float()
	img_ = Variable(img_)
	if CUDA:
		img_ = img_.cuda()
	return img_


def prep_image(img, inp_dim):
	"""Prepare an image (numpy array) for the neural network."""
	orig_im = img
	dim = orig_im.shape[1], orig_im.shape[0]
	img = letterbox_image(orig_im, (inp_dim, inp_dim))
	img_ = img[:, :, ::-1].transpose((2, 0, 1)).copy()
	img_ = torch.from_numpy(img_).float().div(255.0).unsqueeze(0)
	return img_, orig_im, dim


def traffic_light_detect(x, img):
	for i in range(x.shape[0]):
		cls = int(x[i, -1])
		if cls == 9:
			img_copy = img.copy()
			traffic_light_roi = img_copy[int(x[i, 2]):int(x[i, 4]),
										 int(x[i, 1]):int(x[i, 3])]
			if traffic_color_detect(traffic_light_roi) == "green":
				return "green"
			else:
				return "red"
	return "unknown"


def classNum_detect(x):
	people_num = 0
	cars_num = 0
	motors_num = 0
	for i in range(x.shape[0]):
		if int(x[i, -1]) == 0:
			people_num += 1
		elif int(x[i, -1]) == 2:
			cars_num += 1
		elif int(x[i, -1]) == 9:
			motors_num += 1
	return people_num, cars_num, motors_num


def write(output, img, motors_center):
	classes = load_classes('../yolov3/data/coco.names')
	pedestrians_num = 0
	global is_green_light
	for x in output:
		c1 = tuple(x[1:3].int())
		c2 = tuple(x[3:5].int())
		colors = [[225, 0, 0], [0, 225, 0], [0, 0, 225],
				  [225, 225, 225], [205, 90, 106]]
		cls = int(x[-1])
		label = "{},{:.3}".format(classes[cls], float(x[-3]))
		color = random.choice(colors)

		if cls == 9:
			img_copy = img.copy()
			traffic_light_roi = img_copy[int(x[2]):int(x[4]),
										 int(x[1]):int(x[3])]
			if traffic_color_detect(traffic_light_roi) == "green":
				is_green_light = True
			else:
				is_green_light = False
		if cls == 0:
			try:
				if is_green_light:
					if detect_people_if_violation([int(x[3]), int(x[4])]):
						people_center_x = int(c1[0] + (c2[0] - c1[0]) / 2)
						if detect_people_with_motor(people_center_x, motors_center):
							cv2.rectangle(img, c1, c2, colors[1], 1)
						else:
							cv2.rectangle(img, c1, c2, colors[2], 2)
							pedestrians_num += 1
					else:
						cv2.rectangle(img, c1, c2, colors[1], 1)
				else:
					cv2.rectangle(img, c1, c2, colors[1], 1)
			except Exception:
				pass
		elif cls == 2:
			cv2.rectangle(img, c1, c2, colors[0], 1)
		elif cls == 9:
			cv2.rectangle(img, c1, c2, colors[3], 1)
		else:
			cv2.rectangle(img, c1, c2, colors[4], 1)

		t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_PLAIN, 1, 1)[0]
		cv2.putText(img, label, (c1[0], c1[1] + t_size[1] + 4),
					cv2.FONT_HERSHEY_PLAIN, 1, [225, 255, 255], 1)
		cv2.rectangle(img, (100, 450), (1870, 700), [0, 0, 0], 2)
	return pedestrians_num


def arg_parse():
	parser = argparse.ArgumentParser(
		description='YOLO v3 Video Detection Module')
	parser.add_argument("--video", dest='video',
						help="Video to run detection upon",
						default="video.avi", type=str)
	parser.add_argument("--dataset", dest="dataset",
						help="Dataset on which the network has been trained",
						default="pascal")
	parser.add_argument("--confidence", dest="confidence",
						help="Object Confidence to filter predictions",
						default=0.5)
	parser.add_argument("--nms_thresh", dest="nms_thresh",
						help="NMS Threshhold", default=0.4)
	parser.add_argument("--cfg", dest='cfgfile',
						help="Config file",
						default="../yolov3/cfg/yolov3.cfg", type=str)
	parser.add_argument("--weights", dest='weightsfile',
						help="weightsfile",
						default="../weights/yolov3.weights", type=str)
	parser.add_argument("--reso", dest='reso',
						help="Input resolution of the network.",
						default="416", type=str)
	return parser.parse_args()


def onmouse(event, x, y, flags, param):
	if event == cv2.EVENT_LBUTTONDOWN:
		print(x, y)


def load_model():
	print("Loading network.....")
	model = Darknet("../yolov3/cfg/yolov3.cfg")
	model.load_weights("../yolov3/weights/yolov3.weights")
	print("Network successfully loaded")
	model.net_info["height"] = 416
	if CUDA:
		model.cuda()
	model(get_test_input(inp_dim, CUDA), CUDA)
	model.eval()
	return model


# ---- shared detection core ------------------------------------------------

def _run_detection(model, frame):
	"""Core detection pipeline shared by ``target_detect`` and
	``target_detect_2``.  Returns ``(output, orig_im, im_dim)``."""
	confidence = 0.5
	nms_thesh = 0.4
	CUDA = torch.cuda.is_available()
	num_classes = 80
	inp_dim = 416
	bbox_attrs = 5 + num_classes

	img, orig_im, dim = prep_image(frame, inp_dim)
	im_dim = torch.FloatTensor(dim).repeat(1, 2)

	if CUDA:
		im_dim = im_dim.cuda()
		img = img.cuda()

	with torch.no_grad():
		output = model(Variable(img), CUDA)

	output = write_results(output, confidence, num_classes,
						   nms=True, nms_conf=nms_thesh)

	im_dim = im_dim.repeat(output.size(0), 1)
	scaling_factor = torch.min(inp_dim / im_dim, 1)[0].view(-1, 1)

	output[:, [1, 3]] -= (inp_dim - scaling_factor * im_dim[:, 0].view(-1, 1)) / 2
	output[:, [2, 4]] -= (inp_dim - scaling_factor * im_dim[:, 1].view(-1, 1)) / 2
	output[:, 1:5] /= scaling_factor

	for i in range(output.shape[0]):
		output[i, [1, 3]] = torch.clamp(output[i, [1, 3]], 0.0, im_dim[i, 0])
		output[i, [2, 4]] = torch.clamp(output[i, [2, 4]], 0.0, im_dim[i, 1])

	return output, orig_im


def target_detect(model, frame):
	"""Full detection: returns ``(output, orig_im, annotated_frame,
	pedestrians_num)``."""
	output, orig_im = _run_detection(model, frame)
	motors_center = get_motor_poisition(output)
	real_time_frame = orig_im.copy()
	pedestrians_num = write(output, real_time_frame, motors_center)
	return output, orig_im, real_time_frame, pedestrians_num


def target_detect_2(model, frame):
	"""Lightweight detection: returns ``(output, orig_im)`` without
	annotation drawing."""
	return _run_detection(model, frame)

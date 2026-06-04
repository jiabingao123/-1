"""Region-of-interest helpers shared by scripts/ and scripts_2/."""

# Default crosswalk ROI bounds used throughout the project.
DEFAULT_ROI = (100, 450, 1870, 700)


def is_in_roi(position, roi=DEFAULT_ROI):
	"""Return *True* if *position* ``(x, y)`` falls inside the rectangle
	defined by ``(x1, y1, x2, y2)`` in *roi*.

	This single function replaces the formerly duplicated
	``detect_people_if_violation`` and ``detect_motor_if_in_ROI``.
	"""
	x1, y1, x2, y2 = roi
	if x1 < position[0] < x2 and y1 < position[1] < y2:
		return True
	return False


# Backward-compatible aliases
detect_people_if_violation = is_in_roi
detect_motor_if_in_ROI = is_in_roi


def get_motor_position(outputs):
	"""Return a list of center ``(x, y)`` tuples for class-3 (motorbike)
	detections that fall inside the default ROI."""
	motors_center = []
	for output in outputs:
		if int(output[-1]) == 3:
			if is_in_roi([int(output[3]), int(output[4])]):
				center_x = int(output[1] + (output[3] - output[1]) / 2)
				center_y = int(output[2] + (output[4] - output[2]) / 2)
				motors_center.append((center_x, center_y))
	return motors_center


# Keep the original (mis)spelling as an alias so callers don't break.
get_motor_poisition = get_motor_position


def detect_people_with_motor(people_center_x, motors_center):
	"""Return *True* if any motor centre is within 11 px of *people_center_x*."""
	for motor in motors_center:
		if abs(motor[0] - people_center_x) < 11:
			return True
	return False

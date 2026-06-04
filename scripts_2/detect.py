"""Thin wrapper – canonical code lives in shared/."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'shared'))

from color_detection import (  # noqa: F401
	traffic_color_detect,
	detect_color,
	detect_car_color,
)
from roi_detection import (  # noqa: F401
	detect_people_if_violation,
	detect_motor_if_in_ROI,
	get_motor_poisition,
	detect_people_with_motor,
)

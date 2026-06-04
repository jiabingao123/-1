"""Thin wrapper – canonical code lives in shared/video_detection.py."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'shared'))

from video_detection import *  # noqa: F401,F403

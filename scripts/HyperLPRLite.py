"""Thin wrapper – canonical code lives in shared/HyperLPRLite.py."""
import importlib.util as _ilu, os as _os

_spec = _ilu.spec_from_file_location(
    "shared.HyperLPRLite",
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'shared', 'HyperLPRLite.py'))
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith('_')})

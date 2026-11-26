"""Compatibility alias for transactional allocation services."""
from .allocation import *  # noqa: F401,F403
from . import allocation as _core

for _name, _value in vars(_core).items():
    if not _name.startswith('_'):
        globals().setdefault(_name, _value)


def __getattr__(name):
    return getattr(_core, name)

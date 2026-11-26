"""Compatibility alias for allocation persistence models."""
from .allocation import *  # noqa: F401,F403
from . import allocation as _core

LotAllocation = _core.LotAllocationRecord

def __getattr__(name):
    return getattr(_core, name)

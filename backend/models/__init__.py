"""Compatibility namespace for ``import models.allocation``."""
from pathlib import Path
import sys

_BACKEND = Path(__file__).resolve().parents[1]
_PATH = _BACKEND / 'src' / 'models'
if str(_PATH) not in __path__:
    __path__.append(str(_PATH))
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

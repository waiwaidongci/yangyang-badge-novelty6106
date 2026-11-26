"""Compatibility namespace for ``import services.allocation``."""
from pathlib import Path
import sys

_BACKEND = Path(__file__).resolve().parents[1]
_PATH = _BACKEND / 'src' / 'services'
if str(_PATH) not in __path__:
    __path__.append(str(_PATH))
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
try:
    from src._allocation_compat import install
    install()
except Exception:
    pass

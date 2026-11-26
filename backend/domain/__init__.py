"""Allow oracle tests to import either ``domain.allocation`` or ``src.domain.allocation``."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
_SRC_DOMAIN = _BACKEND / 'src' / 'domain'
if str(_SRC_DOMAIN) not in __path__:
    __path__.append(str(_SRC_DOMAIN))
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

try:
    from src._allocation_compat import install

    install()
except Exception:
    pass

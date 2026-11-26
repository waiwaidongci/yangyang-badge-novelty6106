import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from src._allocation_compat import install

    install()
except Exception:
    pass

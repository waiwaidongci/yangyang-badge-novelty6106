import os
import sys

BACKEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend')
if os.path.isdir(BACKEND) and BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

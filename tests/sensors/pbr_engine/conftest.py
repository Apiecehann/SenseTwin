"""Ensure sibling test helpers inside tests/sensors/pbr_engine resolve under repo-root pytest."""
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

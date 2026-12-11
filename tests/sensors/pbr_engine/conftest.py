"""Ensure sibling test helpers inside tests/sensors/pbr_engine resolve under repo-root pytest."""
import sys
from pathlib import Path

import pytest

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


@pytest.fixture(scope="session")
def python_canaries():
    """Render the deterministic Python canary set once per test session."""
    from fixtures import make_renderer
    from golden import render_canaries

    return render_canaries(make_renderer())

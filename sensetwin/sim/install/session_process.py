"""Check an installed environment in a new interpreter, with no stale native imports."""

from __future__ import annotations
from sensetwin.paths import REPO_ROOT

import os
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from sensetwin.sim.install.installer_process import _terminate

if TYPE_CHECKING:
    from sensetwin.sim.install.session import BootSession, RuntimeDepsCfg

# This is a private parent/child channel: only our own config and result are
# serialized, never a user-provided pickle file. Library output stays on stderr.
_CHECK = """
import os, pickle, sys
from sensetwin.sim.install.session import boot
cfg = pickle.loads(sys.stdin.buffer.read())
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
result_fd = os.dup(sys.stdout.fileno())
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
sys.stdout = sys.stderr
session = boot(cfg)
with os.fdopen(result_fd, "wb") as output:
    pickle.dump(session, output)
"""


def check_fresh(cfg: RuntimeDepsCfg) -> BootSession:
    """Read and verify the post-install state with the same interpreter and config."""
    checked = replace(cfg, install=False, publish=False)
    process = subprocess.Popen(
        [sys.executable, "-c", _CHECK],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        start_new_session=os.name == "posix",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    try:
        output, _ = process.communicate(pickle.dumps(checked))
    except BaseException:
        _terminate(process)
        process.communicate()
        raise
    if process.returncode:
        raise RuntimeError(f"Post-install verification exited with code {process.returncode}.")
    return pickle.loads(output)

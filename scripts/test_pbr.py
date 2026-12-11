#!/usr/bin/env python3
"""Run the full suite with opt-in xdist and single-threaded BLAS defaults.

Install with ``python -m pip install -e '.[test]'`` and invoke with
``python scripts/test_pbr.py``. Explicit ``-n``/``--numprocesses`` and
``--dist`` options override the wrapper defaults; all other arguments are
forwarded to pytest. Existing thread-count environment variables are preserved.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

DEFAULT_WORKERS = "4"
DEFAULT_DIST = "loadfile"
THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("-n", "--numprocesses")
    parser.add_argument("--dist")
    options, pytest_args = parser.parse_known_args(argv)
    return options, pytest_args


def defaults(options) -> tuple[str | None, str | None]:
    workers = options.numprocesses
    if workers is None and options.dist != "no":
        workers = DEFAULT_WORKERS
    dist = options.dist
    if dist is None and workers != "0":
        dist = DEFAULT_DIST
    return workers, dist


def command(options, pytest_args: list[str]) -> list[str]:
    workers, dist = defaults(options)
    result = [sys.executable, "-m", "pytest"]
    if workers is not None and workers != "0":
        result.append(f"-n{workers}")
    if dist is not None:
        result.extend(["--dist", dist])
    result.extend(pytest_args)
    return result


def main(argv=None) -> int:
    options, pytest_args = parse_args(argv)
    env = os.environ.copy()
    for variable in THREAD_VARIABLES:
        env.setdefault(variable, "1")
    return subprocess.run(command(options, pytest_args), env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())

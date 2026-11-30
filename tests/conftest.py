"""Bound CPU thread pools in the test runner and its subprocesses.

Small training fixtures run beside another xdist worker. A container can expose
many host CPUs while receiving a much smaller CPU quota; implicit BLAS/OpenMP
pools otherwise spend minutes coordinating tiny batches. Keep test defaults
small while respecting an explicitly configured thread budget. Production
training and the per-test timeout/learning requirements are unchanged.
"""
from __future__ import annotations

import os

for _thread_setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_setting, "1")

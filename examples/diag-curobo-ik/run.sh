#!/bin/sh
# The FK/IK round trip, the solve timings, and an unreachable pose reported rather than raised.
#
# The target configuration is a perturbation of the default one, so IK has to search rather than return the seed; the
# tool re-runs FK instead of trusting the solver's self-reported error. A solve needs a CUDA kernel backend.
python tools/diag_curobo_ik.py --verbose

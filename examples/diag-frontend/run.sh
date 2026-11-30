#!/bin/sh
# Which module each symbol of the `deps` seam actually landed in, and which module each live component came from: a
# candidate that fell back to the stable package is a silent downgrade, so it is read rather than assumed.
#
# `--sim` is written out as the default it is, and it is the half that matters: the symbol table alone answers whether a
# *module* is importable, while building a scene is what says which one the runtime actually used. `--num-envs 4` is
# the smallest scene that still exercises the per-world path, and `--strict` - which would make a losing backend
# candidate a failure rather than a warning - is written out as the one this example does not use, because a candidate
# that lost to a better one is the tier working.
python tools/diag_frontend.py --sim --num-envs 4 --no-strict

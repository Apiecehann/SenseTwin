#!/bin/sh
# The reference object read from USD: its profile, its closed-shell volume and its mass, against the constants the task
# ships - then a spawn, which is what proves the wrapper layer is loadable at all.
#
# `--spawn` is the default and the expensive half; it is written out because the invocation should say which of the two
# checks it runs. `--no-spawn` stops after the measurement and the wrapper checks and needs no simulator, and
# `--verbose` prints every prim and the ring table, which this run does not need.
python tools/diag_cup.py --spawn --no-verbose

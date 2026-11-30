#!/bin/sh
# The cycle against the task's own success predicate: the close press depth, each jaw's peak, and the longest run with
# both jaws loaded.
#
# A distribution over sampled layouts is what this is for, so the run repeats with noise and a fixed seed - without the
# seed each run draws a different set of layouts and two rates are not comparable. It drains resets, so it is not cheap.
# `--every` is the per-step reporting interval, `--point-contacts` would swap the hydroelastic contact model for the
# GJK/MPR baseline, and `--verbose` would print every step - all three written out as the values this run does not take.
python tools/diag_grasp.py --no-verbose --every 10 --repeat 8 --noise 0.030 --seed 7 --no-point-contacts

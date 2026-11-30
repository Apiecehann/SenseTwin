#!/bin/sh
# The contact law the unsolved grip depends on: the stiffness, the realised interference, and the onset geometry at
# close entry - measured with the cup held in place, so it is a law rather than a grasp test.
#
# The seed is the run's seed and it reaches the scene through the config, so the repeats share their sampled layout.
# `--free` measures the grasp case instead of the held one and `--mujoco-contacts` replaces Newton's contact pipeline
# with MuJoCo's own solver - both written out as the values this run does not take. `--floor` is the finger joint
# position the close ramps down to, and `--reset-noise` is written out as the default it is: every repeat keeps the
# arm reset event's own noise, which is what makes the spread a measurement of the scene rather than of the zeroing.
python tools/diag_grip_force.py \
    --no-free \
    --floor 0.02 \
    --repeat 5 \
    --seed 7 \
    --no-mujoco-contacts \
    --reset-noise

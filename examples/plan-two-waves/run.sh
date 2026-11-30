#!/bin/sh
# A run of two waves in ONE process: slots that agree on a task, their overrides and their seed share a simulation.
#
# `--print-only` is the cheap way to see which slots collapse into which wave: it reads the plan and stops, so it needs
# no scene and no GPU. Drop it to run the waves (each slot then runs its own `--episodes`, and the run directories are
# written under `--run-root`); it is written out because the value either way is a statement about the plan.
#
# Every parameter is written out. `--plan` is the one that is absent, because it is the *other* spelling of the two
# `--slot`s - a JSON document instead of the flags - and `--view-port` is the one this run has no value for.
python tools/run_plan.py \
    --slot a@OSL-MoveCup-Franka-Warp-v0:128:8:scripted \
    --slot b@OSL-MoveCup-Franka-Warp-v0:128:8:zero \
    --physics-preset precise \
    --device cuda:0 \
    --seed 7 \
    --cuda-graph \
    --max-steps 20000 \
    --run-root runs \
    --print-every 1 \
    --print-only \
    --view none \
    --view-envs 1

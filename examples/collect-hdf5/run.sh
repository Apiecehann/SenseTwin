#!/bin/sh
# Collect a dataset with the scripted expert: a real run whose recording carries the observations and the actions.
#
# Space x representation x format are INDEPENDENT choices and one dataset is written per combination under
# `<run>/datasets/`. The expert is ONE phase schedule for the whole wave - one episode per environment - so `--episodes`
# is what a collection spends. `--export-successful-only` and `--export-limit` are how a study keeps a fixed-size dataset
# out of a collection that succeeded unevenly (`docs/09-policy` section 4).
#
# The three layers come from `examples/configs/export.yml` rather than from three flags: that sheet is the study's
# statement, so a collection and a `tools/convert_run.py` handed the same file write the same shapes. `--export hdf5` is
# what says THIS run writes datasets at all - a file that states the shapes does not by itself ask for one - and a field
# the file states may not also be a flag: the two would be one setting with two homes.
#
# Every parameter is written out. The two that are not here are the ones this run has no value for rather than ones left
# to a default: `--export-limit` is unset, so the whole wave is kept, and `--sensor-config` is a file this workload does
# not carry - `examples/collect-cameras` is the same collection with the cameras stated.
python tools/run_task.py \
    --task OSL-MoveCup-Franka-Warp-v0 \
    --mode collect \
    --controller scripted \
    --num-envs 64 \
    --episodes 64 \
    --max-steps 2000 \
    --seed 3 \
    --device cuda:0 \
    --physics-preset precise \
    --cuda-graph \
    --run-root runs \
    --tag collect-joint \
    --export hdf5 \
    --export-config examples/configs/export.yml \
    --no-export-successful-only \
    --camera \
    --video-env 0 \
    --video-encoding jpeg \
    --print-every 1 \
    --view none \
    --view-envs 1 \
    --deps auto \
    --no-deps-strict \
    --no-deps-upgrade \
    --no-deps-report

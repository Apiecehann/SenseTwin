#!/bin/sh
# Check this machine against the declared pins and install nothing.
#
# `--check` is the brake that keeps this a report, and `--plan`, `--upgrade`, `--strict` and `--shallow` are the other
# four ways to take it, all written out as the ones this example does not use: `--plan` would print the commands and run
# none of them, `--upgrade` would bring every pin to the newest version its range allows, `--strict` would make a warning
# a failure, and `--shallow` would skip the feature probe this check exists to run. `--vision-tier` is what the run asks
# of the cameras; `--renderers auto` is which rendering paths are judged — the ones this machine has already begun —
# where `none`, `all` or a path name (`ovrtx`, `isaac_sim`) would say it outright. The four parameters that are not here
# (`--root`, `--dists`, `--view`, `--vram`) are the ones this run has no value for, so they keep the environment's own.
#
# `--codes` and `--roots` are deliberately absent: they list and exit, so they are not parameters of a check.
python tools/deps.py \
    --check \
    --no-plan \
    --no-upgrade \
    --no-strict \
    --no-shallow \
    --renderers auto \
    --json runs/deps.json \
    --vision-tier rgbd

#!/bin/sh
# One collection, several looks, one dataset each -- the whole two-step pipeline from a single file.
#
# The economics are why this exists: a physical control step costs 86.8 ms and a drawing of one costs 2.18 ms
# (`tests/integration/test_pose_replay.py`), so collecting a run per look would pay the physics once per look while
# drawing the recorded poses again pays it once for all of them. The sheet states what to collect, which looks to draw
# and how each is exported; this tool decides the order and hands every step to the tool that owns it.
#
# `examples/collect-variants/collect-variants.yml` is the pipeline: a state-only collection of 4 episodes, two
# appearance seeds, and each variant's recording exported through `examples/configs/export.yml`. Every step it runs is
# the command written below it in the log, so any one of them can be run by hand with the same arguments -- `--plan`
# prints the whole chain and runs none of it.
#
# `--no-keep-going` is written out because stopping at the first failure is the default this run wants: a variant that
# cannot be drawn is usually one every later variant would fail on too, and a wave of failures is harder to read than
# the first one. `--only` is the parameter this run has no value for, which is what its absence says: every variant.
python tools/collect_variants.py \
    --config examples/collect-variants/collect-variants.yml \
    --out runs \
    --no-keep-going

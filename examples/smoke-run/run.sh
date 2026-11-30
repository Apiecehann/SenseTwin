#!/bin/sh
# The smoke path: a real run of four environments for two episodes, driven by the zero controller.
#
# It builds the scene, steps it and writes one recording under `--run-root`; `--mode smoke` never keeps frames, so this
# is the cheapest check that the seam, the plant and the task still agree. Run it after any change to them.
#
# Every parameter is written out, the ones this run leaves at their default included, so the invocation is the whole
# statement of the run: `--max-steps` is the cap a two-episode run never reaches, `--no-export-*` is that no dataset is
# written, and `--deps auto` is the check a new machine needs.
python tools/run_task.py \
    --task OSL-MoveCup-Franka-Warp-v0 \
    --mode smoke \
    --controller zero \
    --num-envs 4 \
    --episodes 2 \
    --max-steps 2000 \
    --seed 7 \
    --device cuda:0 \
    --physics-preset precise \
    --cuda-graph \
    --run-root runs \
    --export-chunk 1 \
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

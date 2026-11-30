#!/bin/sh
# The same smoke run as `examples/smoke-run`, drawn through the app-hosted backend instead of the Warp tracer.
#
# The one difference is the sheet: `--task-config examples/configs/isaac-rtx.yml` states the sensors with
# `sensors: {renderer: isaac_rtx}` instead of naming the task on the command line, and that field is what starts the run
# again inside the standalone
# release `ISAACSIM_PATH` names (`deps.app`). So this command is the carrier for everything the suite cannot test on a
# machine that is not inside an app: `tests/integration/test_isaac_rtx_render.py` returns early unless it is, and its
# docstring names this invocation as the way to get there (docs/01-dependencies section 11).
#
# It is slower by one app start - measured on this box, 122.6 s on a cold cache and 5.9 s warm - and it needs the
# `isaac_sim` path begun: `python tools/deps.py --check` says whether it is.
#
# Every parameter is written out, the ones this run leaves at their default included, so the invocation is the whole
# statement of the run: `--max-steps` is the cap a two-episode run never reaches, `--no-export-*` is that no dataset is
# written, and `--deps auto` is the check a new machine needs.
#
# `--video` is the one flag this run states and `examples/smoke-run` does not, because a smoke run keeps no frames
# unless it is asked to and the frames are the proof here: they are drawn through the app-backed renderer, so a
# recording with frames in it is what says the application drew and not merely that it started. One video per declared
# view is then a pure read of the recording (`examples/video-from-recording`).
python tools/run_task.py \
    --task-config examples/configs/isaac-rtx.yml \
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
    --video \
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

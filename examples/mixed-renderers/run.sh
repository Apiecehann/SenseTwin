#!/bin/sh
# Two renderers on two cameras of one run: the demonstration that a backend is a per-sensor statement.
#
# The sheet is `examples/configs/mixed-renderers.yml`, by relative path: it restates the task's own cameras and names a
# backend on each -- the Warp tracer for the wrist view, which is the block's default, and `ovrtx` for the scene view --
# so the two renderers are live in one process, from one scene, at the same time. The task is the same one every other
# sheet states (`OSL-MoveCup-Franka-Warp-v0`), so a drift between the two sheets is a drift between two datasets.
#
# The scripted controller is what makes the frames worth keeping: the zero controller holds the arm still, and this run
# is watched. `--video` is written out because `--mode smoke` never keeps frames without it, and every frame the task's
# cameras saw goes into the recording one frame per view per control step. `tools/video_from_recording.py` reads that
# recording and writes the mp4 with no simulator, which is `examples/video-from-recording/run.sh`.
#
# Every parameter is written out, the ones this run leaves at their default included, so the invocation is the whole
# statement of the run: `--max-steps` is the cap a one-episode run never reaches, `--no-export-*` is that no dataset is
# written, `--deps auto` is the check a new machine needs, and `--tag` names the directory the recording lands in.
python tools/run_task.py \
    --task-config examples/configs/mixed-renderers.yml \
    --mode smoke \
    --controller scripted \
    --num-envs 1 \
    --episodes 1 \
    --max-steps 2000 \
    --seed 7 \
    --device cuda:0 \
    --physics-preset precise \
    --cuda-graph \
    --run-root runs \
    --tag mixed-renderers \
    --export-chunk 1 \
    --no-export-successful-only \
    --camera \
    --video \
    --video-env 0 \
    --video-encoding jpeg \
    --print-every 1 \
    --view none \
    --view-envs 1 \
    --deps auto \
    --no-deps-strict \
    --no-deps-upgrade \
    --no-deps-report

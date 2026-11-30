#!/bin/sh
# Collect the demonstrations a camera-conditioned model is trained on: the same scripted expert, with both views
# observed and their frames kept, exported to LeRobot - which is the copy of a collection that carries the videos a
# training run reads as pictures (`docs/10-export` section 5).
#
# The task is `examples/configs/move-cup.yml` and the cameras are `examples/configs/sensors.yml`, both by relative path:
# the task sheet defines the scene and the cameras it carries, the sensor sheet says what each of those cameras is for
# (both are observed and recorded here), and a flag restating either -- `--task`, `--camera-observe` -- would be one
# statement written twice. The sensor sheet is also why `--video-env all` is written: `--export lerobot` writes one mp4
# per view per episode, so it needs a picture of every episode rather than of environment 0 alone.
#
# Every parameter is written out, this run's own values included, so the invocation is the whole statement of the run.
python tools/run_task.py \
    --task-config examples/configs/move-cup.yml \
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
    --tag collect-cameras \
    --export lerobot \
    --export-space joint \
    --export-representation absolute \
    --export-chunk 1 \
    --no-export-successful-only \
    --sensor-config examples/configs/sensors.yml \
    --camera \
    --video-env all \
    --video-encoding jpeg \
    --print-every 1 \
    --view none \
    --view-envs 1 \
    --deps auto \
    --no-deps-strict \
    --no-deps-upgrade \
    --no-deps-report

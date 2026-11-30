#!/bin/sh
# Bounded load/action/sensor check; no complete task success is claimed.
uv run python tools/run_task.py \
    --task-config examples/configs/cube-plate-smoke-flexiv-robotiq.yml \
    --mode smoke \
    --controller scripted \
    --num-envs 1 \
    --episodes 1 \
    --max-steps 90 \
    --tag robot-modalities-flexiv-robotiq \
    --seed 7 \
    --device cuda:0 \
    --physics-preset precise \
    --cuda-graph \
    --run-root runs/phase-one \
    --export-chunk 1 \
    --no-export-successful-only \
    --camera \
    --video-env 0 \
    --video-encoding jpeg \
    --print-every 1 \
    --view none \
    --view-envs 1 \
    --deps check \
    --no-deps-strict \
    --no-deps-upgrade \
    --no-deps-report

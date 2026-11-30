#!/bin/sh
# Default factory/wood-PBR scene. Run from the repository root after asset fetch.
python tools/run_task.py \
    --task-config examples/configs/move-cup-factory.yml \
    --mode eval \
    --controller scripted \
    --num-envs 1 \
    --episodes 1 \
    --max-steps 2000 \
    --seed 7 \
    --device cuda:0 \
    --physics-preset precise \
    --cuda-graph \
    --run-root runs \
    --export-chunk 1 \
    --no-export-successful-only \
    --camera \
    --video \
    --video-env 0 \
    --video-encoding jpeg \
    --print-every 1 \
    --view none \
    --view-envs 1 \
    --deps check \
    --no-deps-strict \
    --no-deps-upgrade \
    --no-deps-report

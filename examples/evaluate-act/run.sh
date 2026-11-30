#!/bin/sh
# Evaluate a checkpoint: the recorded task spec hash and observation groups are checked, and a mismatch is refused.
#
# A run is a sequence of trials and a trial is a seed, so `--episodes` is the number of layouts: 64 environments at
# `--seed 21` are trials 21..84, one layout each. The checkpoint is named in place of the placeholder - train one first
# (`examples/train-act`).
#
# `--checkpoint` is the statement of where the actions come from, so `--controller` is the one flag it excludes; every
# other parameter is written out, its default included, so the invocation is the whole statement of the evaluation.
python tools/run_task.py \
    --task OSL-MoveCup-Franka-Warp-v0 \
    --mode eval \
    --checkpoint runs/<task>/<train-run>/policy.pt \
    --num-envs 64 \
    --episodes 64 \
    --max-steps 2000 \
    --seed 21 \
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

#!/bin/sh
# How flat is the cost in the number of environments? One width per number, one simulation each, the same scene.
#
# This is the widest example in the repository: 1024 environments is what the 12 GiB card holds at the shipped contact
# model, and the measurement takes minutes. `--steps` and `--warmup` are what make it a measurement rather than a
# stopwatch reading, and `--json` writes the rows the documentation quotes. `--start` and `--limit` bound the `--auto`
# sweep this run does not take, and they are written out because a reader should not have to look up what an omitted
# flag would have done.
python tools/bench_scale.py \
    --task OSL-MoveCup-Franka-Warp-Play-v0 \
    --envs 1,16,64,256,1024 \
    --no-auto \
    --start 16 \
    --limit 32768 \
    --steps 20 \
    --warmup 3 \
    --preset precise \
    --device cuda:0 \
    --cuda-graph \
    --controller zero \
    --json runs/bench_scale.json

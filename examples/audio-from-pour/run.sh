#!/usr/bin/env bash
# First run examples/pour_audio/run.sh and install the FluidSound optional assets.
uv run python tools/audio_validate.py --scenario liquid --output runs/audio/pour-reference --device cpu --physics-device cuda:0 --threads 2 --seed 7 --stage smoke --sample-rate 48000 --timeout 180 --bubble-file runs/audio/pouring/pour/approximate_bubbles.txt

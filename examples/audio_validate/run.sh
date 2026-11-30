#!/usr/bin/env bash
uv run python tools/audio_validate.py --scenario rigid --output runs/audio --device cpu --physics-device cuda:0 --threads 2 --seed 7 --stage smoke --sample-rate 48000 --timeout 180

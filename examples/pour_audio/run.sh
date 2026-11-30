#!/usr/bin/env bash
uv run python tools/pour_audio.py --output runs/audio/pouring --device cuda:0 --seed 7 --physics-hz 240 --sample-rate 48000 --voxel-size 0.01 --duration 3 --threads 2 --controls upright pour stop

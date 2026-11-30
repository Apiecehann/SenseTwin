#!/usr/bin/env bash
python tools/audio_suite.py --no-list --no-status --task all --seed 1043 --episodes 1 --device cuda:0 --run-root runs/audio --no-camera

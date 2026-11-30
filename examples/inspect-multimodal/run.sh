#!/usr/bin/env bash
uv run python tools/inspect_multimodal.py \
  runs/phase-one/sample/franka_panda.h5 --output runs/phase-one/observations \
  --episode 0 --source scene --row 130 --depth-max-m 4

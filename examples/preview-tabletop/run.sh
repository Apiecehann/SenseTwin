#!/bin/sh
uv run python tools/preview_tabletop.py \
  --seed 0 --seed 1 --seed 2 --width 800 --height 600 \
  --device cuda:0 --output runs/phase-one/tabletop

#!/usr/bin/env bash
uv run python tools/contact_audio.py \
  --dotnet dotnet --assembly assets/tools/clatter/Clatter.Core.dll \
  --output runs/phase-one/contact-audio --seed 7 --duration-s 3 \
  --drop-height-m 0.45 --initial-speed-m-s 0 --primary glass_1 --secondary stone_4 \
  --threshold-n 1 --sample-rate 44100 --mix-gain 0.25 --device cuda:0

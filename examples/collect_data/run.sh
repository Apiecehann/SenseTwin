#!/usr/bin/env bash
# Run only after the physical and camera checks described in tasks §52.
python tools/collect_data.py --out data/daily-four --count 50 --seed 20261109 --tasks charger,towel,mug,pick_place --rods 2 --max-consecutive-failures 3 --execute

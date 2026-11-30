#!/usr/bin/env bash
python tools/refine_liquid.py --recording runs/liquid-source/recording.rrd --task-config examples/configs/audio-pour.yml --out runs/liquid-reference --blender blender --stage all --surface volume-constrained --solver pbf --voxel-mm 3.3 --samples 48 --threads 8

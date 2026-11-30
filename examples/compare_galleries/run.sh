#!/bin/sh
python tools/compare_galleries.py \
    --policy runs/presentation/rgb \
    --reference runs/presentation/expert \
    --out runs/presentation/comparison \
    --view closeup

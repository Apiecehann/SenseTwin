#!/bin/sh
# Set --dataset to the HDF5 directory printed by the collection command.
uv run python tools/train_task.py \
  --dataset runs/phase-one/dataset \
  --model-config examples/train-multimodal/model.yml \
  --observation policy --observation force \
  --steps 5000 --batch-size 32 --validation-fraction 0.2 \
  --learning-rate 0.0001 --weight-decay 0.0001 \
  --device cuda:0 --seed 42 --run-root runs/phase-one \
  --tag multimodal --print-every 10

#!/bin/sh
# Train ACT. No simulator, so the GPU is free; the split is by episode and the normalisation is the training half's.
#
# `--dataset` is the directory a collect run wrote, named in place of the placeholder. `--observation` is the study's
# independent variable - a group (`policy`) or one term, in column order - and without it the group the dataset carries
# is used. `--epochs` and `--steps` are mutually exclusive budget units; this is the run `docs/09-policy` section 4
# measures.
#
# The architecture is `model.yml` beside this script and not a list of flags, and a flag that states the model too is
# refused: a run that cannot agree with itself about what it is training is not a run whose record can be trusted.
# Editing the model is editing that file. So `--model`, `--chunk`, `--hidden-dim`, `--backbone` and the encoder flags
# are absent by refusal here and not by omission - and the model's *sensor* side has no flag anywhere, which is why the
# file would also be where a camera this ACT reads is named. What is left - the learning rate, the validation split,
# the decay, the run directory - is written out, this run's own values included.
python tools/train_task.py \
    --dataset runs/<task>/<collect-run>/datasets/joint-absolute/hdf5 \
    --model-config examples/train-act/model.yml \
    --epochs 80 \
    --batch-size 64 \
    --validation-fraction 0.2 \
    --learning-rate 1e-05 \
    --weight-decay 0.0001 \
    --device cuda:0 \
    --seed 1 \
    --run-root runs \
    --tag act-joint \
    --print-every 1

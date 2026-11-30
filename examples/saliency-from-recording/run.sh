#!/bin/sh
# How much did that pixel matter? One trial of a recording is replayed through the checkpoint the run names, the frames
# come out of the recording and no simulator is in the path, and one PNG per frame per camera is written with three
# panels: the frame as recorded, the weight in grey, and the frame times the weight.
#
# `--trial` is the seed of the trial to attribute (a trial *is* its seed), and the other methods are
# `--method occlusion`, `integrated_gradients`, `input_x_gradient` and `attention`. `--steps 4` spreads four rows through
# the trial and `--method gradient` is the cheap one; `--no-all-trials` and `--no-replan` are written out as the values
# this run does not take, so the rows are spread rather than the ones the model was asked at.
#
# The checkpoint the run names has to read a camera: a state-only model has no pixels to attribute, and the tool refuses
# that rather than inventing a picture. Collect with `--camera-observe wrist`, and train with a model file whose
# `sensors.cameras` names the wrist, for one.
#
# The rest of the flags are the attribution's own parameters at the values this run uses: `--score`, `--reduce` and
# `--sign` are how a pixel's channels become one number, `--normalise percentile --percentile 99.0` is how it is scaled
# for the view, and `--gamma`/`--floor` are how it darkens the frame. `--out`, `--views`, `--step`, `--chunk-steps`,
# `--actions` and `--device` are the ones this run has no value for - four of them come from the checkpoint and the
# recording, and `--device` is the cuda device when there is one.
python tools/saliency_from_recording.py runs/<task>/<eval-run> \
    --trial 21 \
    --no-all-trials \
    --steps 4 \
    --no-replan \
    --method gradient \
    --score l1 \
    --sign abs \
    --reduce max \
    --baseline grey \
    --ig-steps 16 \
    --patch 30 \
    --stride 30 \
    --occlusion-batch 8 \
    --normalise percentile \
    --percentile 99.0 \
    --gamma 1.0 \
    --floor 0.0 \
    --page

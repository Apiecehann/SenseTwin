#!/bin/sh
# Train Diffusion Policy. No simulator, so the GPU is free; the model is a denoiser over the action horizon, and one
# answered chunk costs `--diffusion-inference-steps` network passes, which is why the budget below is stated in steps
# rather than in epochs.
#
# `--dataset` is the directory a collect run wrote, named in place of the placeholder. The architecture - the horizon,
# the denoiser and its width, the noise schedule and both step counts - is `model.yml` beside this script, so the
# variation `docs/09-policy` section 11c describes (`--denoiser vit`, a transformer over the horizon) is an edit to
# that file and not an argument here. Every flag that states the model is therefore refused beside `--model-config`
# rather than left out, and what remains is written out.
#
# `--learning-rate` is stated because the loop's default is ACT's 1e-5 and the published Diffusion Policy trains at
# 1e-4. What a model reads - which camera views, and the encoder each one is read through - is `model.yml`'s own
# `sensors:` block, and no flag states any of it: a model that reads pictures says so in the file or not at all.
python tools/train_task.py \
    --dataset runs/<task>/<collect-run>/datasets/joint-absolute/hdf5 \
    --model-config examples/train-dp/model.yml \
    --steps 20000 \
    --batch-size 64 \
    --validation-fraction 0.2 \
    --learning-rate 1e-4 \
    --weight-decay 0.0001 \
    --device cuda:0 \
    --seed 1 \
    --run-root runs \
    --tag dp-joint \
    --print-every 1

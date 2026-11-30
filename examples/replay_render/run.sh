#!/bin/sh
# Draw a collection again under two other looks, without re-running its physics.
# For a task with Python defaults, replace --task-config with --task TASK_ID.
#
# The recording is the input and the run directory is named in place of the placeholder: collect one first with
# `--task-config examples/configs/move-cup-appearance.yml --sensor-config examples/configs/sensors.yml --video-env all`,
# because a replay needs a recording that holds where its bodies were (every run does now), frames of every world
# (`--video-env all`) and the same camera roles the pass below states -- the roles are part of the spec hash it checks.
#
# The task sheet is the *same file* the collection was made with, and that is not a convenience: a replay is refused
# unless the scene it rebuilds publishes the spec hash the recording states, and the appearance statement is part of that
# hash. The shipped `examples/configs/move-cup.yml` leaves every appearance range at zero, so a run of it has one look
# and nothing to vary; this sheet states a rig and a paint, which is what there is to draw again.
#
# `--sensor-config` is the sheet the collection was made with too: which cameras a run carries and which of them enter
# the MDP are part of the same hash, and the roles are that statement (`docs/02-tasks` section 6a). It cannot state a
# lens or a position -- those are the task sheet's -- so a replay that draws a moved camera is given a task sheet with
# that camera's `eye` set, which is what `tools/collect_variants.py` writes for one.
#
# `--appearance-seed` is written out twice because a variant is a *seed*: the same seed is the same look and another
# seed is another one, and the two runs land in directories named after them. `--tag` is deliberately absent — the
# default names each variant after its own seed, and one tag for two runs would be one directory for two runs.
#
# `--num-envs` and `--num-steps` are this run's own values and the collection's are what they are set to; `--out`,
# `--video-env` and `--video-encoding` are stated rather than left out because they are the ones a *dataset* needs.
python tools/replay_render.py \
    --recording runs/<task>/<appearance-source-run> \
    --task-config examples/configs/move-cup-appearance.yml \
    --sensor-config examples/configs/sensors.yml \
    --appearance-seed 7 \
    --appearance-seed 8 \
    --out runs \
    --num-envs 2 \
    --num-steps 256 \
    --video-env all \
    --video-encoding jpeg \
    --physics-preset precise \
    --warmup-frames 64 \
    --render-long-edge 2048 \
    --crf 16 \
    --seed 7

# For native-resolution video, omit --appearance-seed/--video-env and add
# --presentation-out runs/presentation. Use the original task/sensor config.

# Add --presentation-config examples/replay_render/presentation.yml for a close-up,
# fixed task lighting and shadow rays. This option is only valid with --presentation-out.
# Audio vessel tasks can use examples/replay_render/audio-contents.yml for an interior view.
# Slosh/shake use audio-vessel-contents.yml to look into the cup below the gripper.

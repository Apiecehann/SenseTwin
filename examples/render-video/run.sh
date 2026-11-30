#!/bin/sh
# A video of a run's *state*: collision meshes at their live poses with the contact forces annotated, drawn with no
# camera in the path. A camera's own frames are `examples/diag-camera`.
#
# The panels are labelled from the mount each was drawn through, and a wrong prim path draws a plausible other scene,
# which is why `--views` is written out. `--task-config` is written out for the same reason and cannot be defaulted: the
# task carries no camera of its own, so the sheet's `sensors:` block is where the two measured mounts are stated
# (`docs/02-tasks` section 13). `--stride` and `--fps` decide how much of the run the file holds, and `--frames` is the
# cap on it.
#
# `--controller scripted` is the expert this video is of, `--approach top` and `--no-freeze-after-close` are the grasp
# this run uses rather than the pinned control case, and `--no-newton-reference` is that the solver settings stay the
# task's own instead of being copied from Newton's example. `--width`/`--height` are the panel size; the lens parameters
# (`--projection`, `--fov`, `--scale`, the two distortion models) are absent because this run draws through each entry's
# own optics, which is a value the sheet has and the command line does not. `--pad-scale-mm` is written out because the
# tool has a value for it and does nothing here: this sheet declares no pad, and `--pads` is absent for the same reason
# in reverse — it defaults to nothing, and nothing is the statement.
python tools/render_video.py \
    --task-config examples/configs/move-cup.yml \
    --controller scripted \
    --approach top \
    --no-freeze-after-close \
    --no-newton-reference \
    --frames 240 \
    --stride 1 \
    --fps 30 \
    --width 960 \
    --height 540 \
    --views wrist,scene \
    --pad-scale-mm 1.0 \
    --out runs/videos/move-cup.mp4

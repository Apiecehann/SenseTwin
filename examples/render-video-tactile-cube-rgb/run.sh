#!/bin/sh
# The same cube, close and lift as `examples/render-video-tactile-cube/`, with the pads **photographed by the Taccel
# network** instead of painted at a depth scale: the panels are the two files the sheet names (`mlp`, `reference`), and
# what they show is that network's answer for the gel's deformation at each frame.
#
# `--task-config examples/render-video-tactile-cube-rgb/pads.yml` is written out and cannot be defaulted, for the reason
# `examples/render-video/run.sh` gives: the task carries no camera of its own, so the sheet's `sensors:` block is where
# the mounts and the pads are stated (`docs/02-tasks` section 13). The scene is `examples/render-video-tactile-cube/`'s,
# so what the close does is that example's measurement: the pads meet the cube's face at control step **107**, the
# criterion is satisfied at **110**, the phase hands over at **162**, and the pair sits **0.7501 / 0.7591 mm** into the gel
# there. What is *not* the same is the picture's grid: a
# colour frame is a ray cast plus a residual on a photograph, and a photograph is one image at one size, so these pads are
# on the asset's own **400 x 400 at 79.375 um/px** rather than on the 64 px that tiles the gel (section 14.4).
#
# **A colour frame has no scale over it, and `--pad-scale-mm` is not read on this path.** It is written out because it is a
# parameter of the run and a reader must not have to look up what an omitted flag would have done
# (`tests/test_examples.py`). The two camera panels are this tool's software rasteriser, which is what
# `--no-newton-reference` and the absent lens flags say about the solver and the optics
# (`docs/04-hardware` section 14.6).
#
# **A marker's motion is a projection of the gel's, and the grid is what decides how many pixels it is.** Measured over
# the shipped carry the furthest marker of either pad moves **3.17 / 3.20 px**, and **9.5 / 9.8 px** on the first step of
# the lift where the object's weight arrives — against **0.41 px** for the same displacement through the same gel on the
# depth-plane sheet's 0.625 mm/px. The plane beside it reads **0.2917 / 0.2973 mm** at its own deepest against
# **0.5733 / 0.5958 mm** on the coarse grid: a ray cast and a projection are both functions of the grid, so the two sheets'
# panels are two reads of one deformation and a number does not transfer between them. What carries the marker's motion is
# the caption rather than a plot, and the caption prints the **larger of the two axes** — 6.2 px at that first lift step
# against the 9.5 px above.
# The object is a field of the sheet
# (`cup_spawn_mode: cube`) and not a flag: `tests/test_examples.py` says a setting a config states is not written out.
python tools/render_video.py \
    --task-config examples/render-video-tactile-cube-rgb/pads.yml \
    --controller scripted \
    --approach top \
    --no-freeze-after-close \
    --no-newton-reference \
    --frames 240 \
    --episodes 1 \
    --stride 1 \
    --fps 30 \
    --width 960 \
    --height 540 \
    --views wrist,scene \
    --pads pad_left,pad_right \
    --pad-scale-mm 1.0 \
    --out runs/videos/move-cup-tactile-cube-rgb.mp4

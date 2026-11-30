#!/bin/sh
# A video of the close that **ends on the pads**: the benchmark 60 mm cube between the two gels, from the descent through
# the close and into the lift.
#
# `--task-config examples/render-video-tactile-cube/pads.yml` is written out and cannot be defaulted, for the reason
# `examples/render-video/run.sh` gives: the task carries no camera of its own, so the sheet's `sensors:` block is where
# the mounts *and* the pads are stated (`docs/02-tasks` section 13). `--views` and `--pads` are written out because a
# wrong name draws a plausible other video, and the order given is the panel order: wrist | scene | pad_left | pad_right.
#
# **`--frames 240` covers the three things worth seeing, and `--episodes 1` is what makes it one run.** The close enters
# at control step **98**, the pads meet the cube's own face at **107** and **1.19 mrad** off it, the grip verifies at
# **110** and the phase hands over on its own ramp at **162** — **64** steps after it entered — where the pads' own
# particle press is **0.750-0.759 mm** and the gel meets the cube on **270** particles of its face
# (`tests/integration/test_tactile_pad.py`). The lift then brings the cube with the pads: measured over the first 60 steps
# of it, the object rises **+141.5 mm** of the **150 mm** the tool climbs while sliding **0.71-0.75 mm** inside them over two
# runs of the case, with its lowest point where the handover left it. So the recording runs past the press rather than stopping at it, and what it
# shows at the end is a carried object (`docs/04-hardware` section 14.7).
#
# **`--pad-scale-mm 1.0` is the shipped scale, and it is the one field the panel's gradation is decided by** — a plane is
# painted on this and never on the grid's `depth_clip`. This file used to state **5.0**, written for a press of
# **2.60-4.77 mm** that no route reaches any more: the deepest pixel these two panels cast over the close and the lift's
# first second is **0.573 / 0.596 mm**, which the millimetre paints at **146 / 151 of 255** and the 5 mm at **29 / 30** — a
# panel a reader takes for a dead sensor. The pads' own *vertex* read of the same carry is **0.778 / 0.781 mm**, a third
# deeper, because a panel paints the ray cast and not the press. The panels are the *sensors'* own output — the depth plane the ray cast at each deformed coat
# returns, painted on that scale with the pad's **64 own markers** over it — while the two camera panels are this tool's
# software rasteriser, which is what `--no-newton-reference` and the absent lens flags say about the solver and the optics
# (`docs/04-hardware` section 14.6).
#
# **The object is stated in the sheet and not by a flag**, which is why this example has a sheet of its own: the object
# is a field of the task config (`cup_spawn_mode: cube`), and `tests/test_examples.py` says a setting a config states is
# not written out again.
python tools/render_video.py \
    --task-config examples/render-video-tactile-cube/pads.yml \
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
    --out runs/videos/move-cup-tactile-cube.mp4

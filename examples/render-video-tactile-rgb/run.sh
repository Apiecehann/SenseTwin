#!/bin/sh
# A video of a grasp **through two gel pads' own colour cameras**: the two measured mounts beside the two frames Taccel's
# colour network draws.
#
# `--task-config examples/configs/tactile-pads-rgb.yml` is written out and cannot be defaulted, for the reason
# `examples/render-video/run.sh` gives: the task carries no camera of its own, so the sheet's `sensors:` block is where
# the mounts *and* the pads are stated (`docs/02-tasks` section 13). `--views` and `--pads` are written out because a
# wrong name draws a plausible other video, and the order given is the panel order: wrist | scene | pad_left | pad_right.
#
# **This is the colour twin of `examples/render-video-tactile/run.sh`, and the sheet is the whole difference.** That
# sheet photographs its pads at 64 x 64 with 0.625 mm pixels so the picture tiles the whole 40 mm gel; a colour frame is
# a residual on a 400 x 400 photograph, so this one photographs them at the tier's own 400 x 400 and 79.375 um/px, which
# spans the pad's central **31.67 mm** and holds all 64 fabricated markers inside it (section 14.4). The two files the
# network needs are Taccel's and are not tracked, which is why the sheet that states them is a separate sheet.
#
# **`--frames 140` is an upper bound on the recording and `--episodes 1` is what makes it one run.** The scripted close
# begins at control step ~100, and the **25 mm** object this sheet states is met **60** control steps into a close whose
# ramp is **100** long: a pad's contact face stands 6.93 mm inside its jaw, so the ramp arrives at the *end* of its travel
# for such an object. The pads' own surface gets there first — a particle contacts from its radius plus the pipeline's
# margin, so the object is met at control step **136-138** and what ends the run four to twelve steps later is that
# contact (`docs/04-hardware` section 14.4). So whether these panels carry a print or the gel's own state depends on how
# deep the press gets before that end (`tests/integration/test_close_reach.py`;
# `examples/render-video-tactile/run.sh` measures what the depth planes of the same cycle read on both outcomes). The
# recording is bounded so that a cycle is
# watched to its own end rather than to a frame count. Where the cycle
# *ends* moves between runs, and that is why both flags are here: measured over nine
# runs of this scene the last step before the end was 129, 148, 150, 152, 154, 157 and 158, one run ran past 160 without
# ending at all, and one episode ended at 129 by dropping the cup — so the recording stops at whichever comes first and
# keeps every frame it drew (`--episodes 1` is what stops the frame where the cup is dropped from being followed by a
# fresh scene's). What ends it is the **physics** and not the pose: the failure arrives as a singular-matrix report out
# of a damped solve, which can only be singular when the arm's own state is not finite
# (`hardware.kinematics.solve_position_step`), and `examples/render-video-tactile/run.sh` has the measurement. Re-tuning
# the descend and the close for a fingertip that stands 6.93 mm proud of its jaw is the next task-level measurement
# (`docs/04-hardware` section 14.5).
#
# **The object is a bar, which gets its edges into the frame's *field of view* and not into the frame.** A
# **25 x 25 x 60 mm** bar (`tasks.kit.BAR_SIZE`, `cup_spawn_mode: bar`) is narrower than the picture's **31.67 mm**, where
# the benchmark's **60 mm** cube covers the gel completely and leaves a frame of nothing but the gel's own squeeze. And a
# narrower object buys a smaller *print* rather than an edge, because that is what a plane is: measured on the simplest
# press this sensor can be given — a flat **16 mm** square indenter, square on a pinned pad — the plane steps
# **0.0024 mm** across the indenter's own edge against the **0.0024 mm** it steps anywhere and a **0.0540 mm** peak, while
# its extent is the object's to about two points (**20.74 %** of pixels above half the peak against a **25.52 %**
# footprint). These frames therefore carry the gel's own squeeze as *shading* rather than an edge of the bar —
# `examples/configs/tactile-pads.yml` has the numbers and what causes them.
#
# The pad panels are the *sensors'* own output — the frame `VbtsRenderer.render` makes, which is one ray cast, the coat's
# normal blended across the triangle each ray hit, and Taccel's MLP answering a residual in [-1, 1] that is added to the
# reference photograph — with the pad's **64 own markers** over it, drawn where the deformed coat puts them and with
# nothing beside them: a printed dot deforms with the gel it is printed on, so a sensor's photograph shows a dot rather
# than a dot, a ghost of where it was and a line joining them. A colour frame has no scale over it and `--pad-scale-mm` is
# not read on this path; it is written out because it is a parameter of the run and a reader must not have to look up what
# an omitted flag would have done (`tests/test_examples.py`). The two camera panels are this tool's software rasteriser,
# which is what `--no-newton-reference` and the absent lens flags say about the solver and the optics: both stay the
# task's and the sheet's own (`docs/04-hardware` section 14.6).
#
# A marker's motion is small at this scale, so the caption states it in pixels rather than the panel plotting it, and that
# number is the one thing on the panel that is a contact rather than a shade. `--pad-scale-mm 1.0` is the depth-plane
# scale, written out for the same reason: it is what a panel paints when the sheet states no network.
python tools/render_video.py \
    --task-config examples/configs/tactile-pads-rgb.yml \
    --controller scripted \
    --approach top \
    --no-freeze-after-close \
    --no-newton-reference \
    --frames 140 \
    --episodes 1 \
    --stride 1 \
    --fps 30 \
    --width 960 \
    --height 540 \
    --views wrist,scene \
    --pads pad_left,pad_right \
    --pad-scale-mm 1.0 \
    --out runs/videos/move-cup-tactile-rgb.mp4

#!/bin/sh
# A video of a grasp **through two gel pads**: the two measured camera mounts beside the two pads' own depth planes.
#
# `--task-config examples/configs/tactile-pads.yml` is written out and cannot be defaulted, for the reason
# `examples/render-video/run.sh` gives: the task carries no camera of its own, so the sheet's `sensors:` block is where
# the mounts *and* the pads are stated (`docs/02-tasks` section 13). `--views` and `--pads` are written out because a
# wrong name draws a plausible other video, and the order given is the panel order: wrist | scene | pad_left | pad_right.
#
# **`--frames 140` is an upper bound on the recording and `--episodes 1` is what makes it one run.** The scripted close
# begins at control step ~100, and a 25 mm object is one it has to travel most of its ramp to reach: its pads meet the
# object **60** control steps into a ramp of **100** (`tests/integration/test_close_reach.py`). The pads' own surface
# reaches past that, though — a particle contacts from its radius plus the pipeline's margin — so the object is met at
# control step **136-138** and what ends the run four to twelve steps later is that *contact*, not the ramp
# (`docs/04-hardware` section 14.4). How deep the last frames' press gets is therefore decided by where that end lands:
# measured on one run of this command, the last frame's two panels read a mean of **0.0113 mm** and **0.0625 mm** over
# **31.96 %** and **50.68 %** of their pixels, with a deepest pixel of **0.0941 mm** and **0.3333 mm**, against
# **0.0000 mm** on the same panels' first frame; another run of the same command read **0.0011 mm** and **0.0013 mm**
# over **5.86 %** and **10.96 %**, because there the close had not arrived. Where the cycle
# *ends* moves between runs, and that is why both flags are here: measured over nine runs of this scene the last step
# before the end was 129, 148, 150, 152, 154, 157 and 158, one run ran past 160 without ending at all, and one episode
# ended at 129 by dropping the cup — so the recording stops at whichever comes first and keeps every frame it drew
# (`--episodes 1` is what stops the frame where the cup is dropped from being followed by a fresh scene's).
#
# **And what ends it is the physics rather than the pose, which the sentence above said otherwise for two rounds.** The
# failure arrives as `torch.linalg.solve` reporting a singular matrix, and that is the *report* and not the cause: the
# solve is damped (0.08), so it is positive definite for any finite Jacobian and can only be singular when the arm's own
# state is not finite — `hardware.kinematics.solve_position_step` says so by name now, and `tools/diag_grasp.py` has
# always called it a cycle that "blew up". Measured on this cycle: 143 control steps of a finite, quiet hold (|velocity|
# under 0.02 rad/s with the tool on its target) and then every joint, the tool point and the Jacobian are `nan` at once.
# **And what it is *not* is the pacing**: the pads meet a 25 mm object about twenty control steps before the close's own
# ramp would put their faces on it, so the contact is what the cycle dies of and re-tuning the descend would move the
# death with it rather than past it (the measurement is `docs/04-hardware` section 14.4).
#
# **The object is a bar, which gets its edges into the picture's *field of view* and not into the picture.** A
# **25 x 25 x 60 mm** bar (`tasks.kit.BAR_SIZE`, `cup_spawn_mode: bar`) is narrower than the picture's **31.67 mm** and
# still wider than the pads' own **17.56 mm** face, where the benchmark's **60 mm** cube covers the gel completely and
# leaves a picture of nothing but the gel's own squeeze. And that is all a narrower object can buy, because a depth plane
# is a distance to a **continuous** surface: measured on the simplest press this sensor can be given — `tools/diag_tactile.py`'s
# flat **16 mm** square indenter, square on a pinned pad, so its own edge is the only boundary in the plane — the plane's
# peak is **0.0540 mm** and it steps **0.0024 mm** across that edge, the same as the **0.0024 mm** it steps anywhere, while
# its extent is the object's exactly (**20.74 %** of pixels above half the peak against a **25.52 %** footprint).
# `examples/configs/tactile-pads.yml` has the rest of the numbers and what causes them.
# **The pads meet the object, and the meeting is what ends the run** — not the close's own length. A gel particle
# contacts a shape from its radius plus the pipeline's margin (**0.5 + 0.25 mm**), so a pad's surface reaches **0.75 mm**
# past the face it is stated at and a **25 mm** object is met at control step **138**, where the ramp's own contact
# step is **160** (`tests/integration/test_tactile_pad.py`). One step later the cycle is over, with **0.0003 mm** of press
# over **15.6 %** of a panel: the meeting throws the object. **The benchmark's 60 mm cube is the other case and the pads
# *carry* it** — on the **coupled** route, which is the one `examples/render-video-tactile-cube/pads.yml` states: its own
# close ends on the pads (`control.scripted.PAD_GRASP_PRESS`), its cycle runs all eight phases, the gel meets it on **270**
# particles at a **0.3061 mm** deepest overlap, which the model's own particle-against-shape law puts at **1.64 N** against
# the cube's own **2.12 N** weight, and the lift brings it **141.5 mm** of the tool's **150 mm**
# (`docs/04-hardware` section 14.7, `tests/integration/test_tactile_pad.py`). This sheet states no coupling, so it runs
# the proxy route, where that same press shears through the jaws and the cube is not carried.
#
# The pad panels are the *sensors'* own output — the depth plane the ray cast at each deformed coat returns, painted on
# `--pad-scale-mm` with the pad's **64 own markers** over it, and nothing else — while the two camera panels are this
# tool's software rasteriser, which is what `--no-newton-reference` and the absent lens flags say about the solver and the
# optics: both stay the task's and the sheet's own (`docs/04-hardware` section 14.6). The dots are drawn where the
# deformed coat puts them, and their *motion* is the caption's job rather than the picture's: a sensor photographs a dot,
# not a dot and a line to where it used to be. The number is the one thing on the panel that is a contact rather than a
# shade: measured at the close's own press, the furthest marker of the pair has moved **1.6353 mm**, against at
# most **0.0026 mm** over the steps where the arm is moving fastest and nothing is touching either pad
# (`tests/integration/test_tactile_pad.py`).
#
# `--pad-scale-mm 1.0` is written out because it is the number that makes the panel readable, and it is chosen against
# this sensor's measured ends: the **0.0003 mm** a pad reads while the arm moves at its fastest — a subtraction rather
# than a quiet pad, because the plane has the gel's own transport taken off it (`hardware.sensors.vbts`,
# `tests/integration/test_tactile_pad.py`) — and the **0.0540 mm** a 2 mm indenter push makes at its deepest
# (`tools/diag_tactile.py`), against a grid that clips at 3 mm — so a millimetre shows the press and leaves a saturated
# pixel to mean a point deeper than the whole scale rather than a shade.
python tools/render_video.py \
    --task-config examples/configs/tactile-pads.yml \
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
    --out runs/videos/move-cup-tactile.mp4

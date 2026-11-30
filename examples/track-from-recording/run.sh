#!/bin/sh
# Where did the hand go? One trial of a recording, drawn three ways: a plan view at a scale in metres, a perspective
# view from the side of the workspace the scene camera stands on, and the same path painted on the frames that camera
# recorded. Nothing here renders: the poses are the run's own `robot/state/ee_pose` rows and the frames are its own, so
# the tool is a reader of the recording and needs no simulator, no GPU and no camera tier.
#
# The recording is named in place of the placeholder: a collect or eval run writes it as `recording.rrd` in its own
# directory. The run has to have asked for forward kinematics - `python tools/run_task.py ... --export hdf5
# --export-space ee` - because that is what writes the tool poses; a recording without them is refused rather than drawn
# empty.
#
# `--trial 0` is the seed-indexed selection this run takes and it is what retires `--all` (which the run does not want,
# and which `--seed` cannot state beside it). `--world`, `--overlay`, `--stills` and `--video` are the four pictures at
# the values this run takes, and `--no-whole-trial` is written out because a still is what the run had done by the step
# it is at and not where it was going to go.
#
# The three that make the track visible are written out as the values this run takes: `--scale 2` enlarges a recorded
# frame before anything is drawn on it (the mounts record 480x270 and the whole path of a trial is about twenty pixels
# across one), `--inset` pastes a fixed plan view of the whole trial into a corner, and `--inset-scale 0.35` is how much
# of the shorter side it takes. The line's own width is not a flag: it is the panel's height over ninety, capped by the
# path's own size on the paper, because a camera fixed in the world draws this task's motion inside a hundred pixels and
# a panel-wide stroke there is a blob.
#
# The rest are this tool's own parameters at the values the shipped task's geometry is read at: a 960x540 world view,
# 15 % of the path's extent as border, a 45-degree perspective lens looking from -52 degrees of azimuth and 30 of
# elevation. `--out`, `--seed`, `--views`, `--step` and `--list` are the ones this run has no value for - the output
# directory, the views and the rate all come from the recording, and the other two ask a question rather than configure
# a run.
python tools/track_from_recording.py runs/<task>/<collect-run> \
    --env 0 \
    --arm 0 \
    --trial 0 \
    --world \
    --overlay \
    --stills \
    --video \
    --no-whole-trial \
    --scale 2 \
    --inset \
    --inset-scale 0.35 \
    --steps 3 \
    --width 960 \
    --height 540 \
    --margin 0.15 \
    --fov 45.0 \
    --azimuth -52.0 \
    --elevation 30.0 \
    --ticks 12 \
    --tick-fraction 0.06

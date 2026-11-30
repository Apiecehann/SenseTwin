#!/bin/sh
# One video per episode of a recording, named by the trial's seed and its outcome, plus a gallery that groups them.
#
# The frames are the run's own - recorded per declared view per control step - so this needs no simulator and is a pure
# reader of the recording. The recording is named in place of the placeholder: a collect or eval run writes it as
# `recording.rrd` in its own directory.
#
# `--per-episode` is written out as the value this run takes (a hundred trials want a hundred videos and not one long
# one) and `--panel` as the default it is, which is the side-by-side video of the views named. `--out` and `--views` are
# this run's own; `--fps`, `--env` and the lens parameters are absent because their value is the recording's, which is
# what the absence says.
python tools/video_from_recording.py runs/<task>/<collect-run> \
    --views wrist,scene \
    --panel \
    --per-episode \
    --out runs/videos/collect

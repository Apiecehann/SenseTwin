#!/bin/sh
# The camera tier against the mounts the sheet states: pose error in mm and mrad, the clear-colour share, the number of
# distinct colours, the centre ray's distance per scripted phase, one video plus stills per view, and one depth picture
# per view beside the colour video.
#
# `--every` is how often the pose is compared against the *live* body pose, and the comparison drifts while the arm
# moves, so the strict bound is checked at rest. A view that draws nothing exits 3, which is the one failure a frame of
# the right shape would otherwise hide.
#
# `--steps 60` is a slice of the task's 660-step cycle and `--every 10` is how often the pose is compared, which is
# enough to cross every scripted phase at a cost this check can be run at. `--video` is written out as the default it is
# (a video per view), `--depth-video` as the default it is (a grey depth picture per view, on the range that view
# measured), and `--cost-steps` prices the tier against the same run with no frame read.
# `--task-config` is the sheet `tools/run_task.py` reads too, so a still is drawn under the same lighting, paint and sky a
# collection would be: it is what makes this the tool to *look at* an appearance statement with (`docs/02-tasks` §10).
python tools/diag_camera.py \
    --views wrist,scene \
    --task-config examples/configs/move-cup.yml \
    --envs 1 \
    --controller scripted \
    --steps 60 \
    --every 10 \
    --fps 30 \
    --stills 4 \
    --video \
    --depth-video \
    --cost-steps 20 \
    --run-root runs \
    --seed 0

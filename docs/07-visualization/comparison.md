# 07 Visualization - matched expert/model comparison

## 17. Comparing recorded executions
`tools/compare_recorded_trajectories.py` compares a successful scripted expert
with a model rollout in the same plug/socket layout and initial robot state.
It uses measured tool poses, not image tracking or sampled future actions.
The recorded scene camera mount and lens project both world-frame paths.
Green is expert and red is model. Pale dashed paths show the complete reference;
bright paths show elapsed execution. Alignment uses simulator time at the
recorded rate, with no time warping. Beyond the expert endpoint, same-time
error is unavailable rather than an error against a held terminal state.
Each recording produces its own annotated scene video. Joint/gripper traces,
Cartesian traces and a 3D path plot accompany machine-readable CSV/JSON data.
The comparison is a geometric overlay; lines do not model scene occlusion.

The wrist overlay reconstructs the camera's moving panda_hand frame per row.
The recorded tool is the finger-link midpoint, so the hand translation subtracts
the rotated Franka hand-to-tool offset (0,0,0.0584 m). Both world paths are
projected into the background recording's current wrist camera, not each path's
own camera. Out-of-view portions are clipped and a fixed world-XY inset remains
visible. Recorded orientations are xyzw. Scene outputs retain their fixed camera.

`tools/compare_wrist_trajectories.py --comparison FILE --scale 3` writes
the wrist-only overlays while retaining the scene outputs.

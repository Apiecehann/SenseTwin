# 07 Visualization — inspecting a multimodal dataset

## 15. RGBD, visible point clouds and force on one clock

`tools/inspect_multimodal.py` reads an exported HDF5 episode. It plots the raw
RGB, metric ray depth, camera-derived points transformed by the recorded camera
pose, and the two measured body contact resultants. The point plot and PLY contain
visible depth pixels only; they do not read object meshes or privileged state.
NaN/mask-invalid pixels are excluded. The force plot uses named schema columns
and displays the separate validity flag.

The 30 Hz video follows dataset timestamps without acceleration. Cached camera
frames retain their acquisition time; the overlay reports their age at each action
decision. Overlays and force plots use episode-relative seconds; the sensor
simulation clock is shifted by the recorded episode origin. The CSV includes
both episode and simulation decision time, and JSON records that origin.
A dataset whose timestamps are not uniformly spaced is rejected by this
fixed-rate video writer. The tool writes PNG, MP4, world-frame PLY, force CSV and
JSON metadata, preserving units and source names.

The inspection panels show the **stored sensor resolution**, including deliberately
small policy inputs. Enlarging such a panel does not recover detail. For a clear
presentation of the same physical trajectory, use the native-resolution replay
in `docs/11-recording` §14; that video must be labelled as a pose replay, not as
the policy's original RGB observation.


Gallery entries may include per-view posters, labels and a frame rate. The page
offers outcome/seed filters and one transport per trial for all its views: play,
pause, seek, frame step, playback speed and the recorded result frame. Source
outcomes remain unchanged. Timeline positions do not infer manipulation phases.
The HTML embeds its CSS and JavaScript and works offline with relative media paths.


`tools/compare_galleries.py` joins a policy and reference presentation by seed.
It requires matching source specification hashes, frame rates and a named view.
Each view labels its own outcome and duration; the trial summary retains the
policy result. The longest trajectory drives playback, and the shorter view
holds its final frame. This is an inspection aid, not a new policy evaluation.

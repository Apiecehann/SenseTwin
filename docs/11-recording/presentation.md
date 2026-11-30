## 14. Native-resolution presentation of an existing trajectory

The presentation branch of `tools/replay_render.py` takes the **original** task/sensor sheet,
`--presentation-out` (an empty directory), `--render-long-edge` (default 2048 pixels), and
`--crf` (default 16, H.264). It checks the source contract before changing camera resolution. Frame-bearing
recordings require the original full spec hash. Explicit `--no-camera` recordings
require the original geometry hash and every declared camera view, as in §13.
Their lens and placement come from the supplied source sheet, since no camera
was built or measured during collection.
Every camera retains its placement, lens and exact aspect ratio; incompatible odd dimensions are refused.
It renders recorded poses directly through the original backend, with no image enlargement and no
physics steps during the replay. Source observations, checkpoints and episode outcomes remain unchanged.

Outputs are one MP4 per completed episode/view, a gallery, first-frame PNGs and presentation metadata.
The frame rate is the recorded control rate, so playback is 1x. Cameras are forced due at each replay
row; these images may therefore be more frequent than the original observation samples.
A short `--num-steps` probe with no complete episode writes a preview, never a claimed episode outcome.
No replacement training recording is written: high-resolution presentation is not the image the policy saw.
The source hash, dimensions, codec, camera optics and render wall time are in `presentation.json`.
The source seed rebuilds static appearance; pose channels do not recover per-episode material randomization.
The regular recording-to-recording branch retains its existing full-spec and
state-only geometry gates.


Presentation may name `--presentation-config examples/replay_render/presentation.yml`.
The strict sheet adds named record-only cameras while retaining every original view.
It may replace the presentation lighting and enable Warp shadow rays; these settings
are applied only after the original source spec has passed validation. Camera names
cannot collide with source sensors. The manifest records added views, complete camera
placements, lighting and shadow settings. No dataset or outcome is regenerated.

# 07 Visualization — a trial's path through the world, and the frames it went through

## 12. A trial's tool path

`tools/track_from_recording.py`, over `visualization.track`. A recording holds every control step's measured tool
poses (`robot/state/ee_pose` — position then `xyzw`, one block per arm, `docs/11-recording` §2) and the frames its
cameras saw, so "where did the hand actually go" is a question that file already answers: no simulator, no renderer, no
second run, and no camera tier — a path is arithmetic on the states a run already wrote down.

    python tools/track_from_recording.py runs/<task>/<run> --seed 1043

- **The path is the measured tool point of one trial**, one point per row of one environment, in metres. A trial is an
  episode's rows (`Recording.episode_rows`), so the path is the window the run called a trial and not the file.
- **Two pictures per trial, and they answer different questions.** The **plan** view looks straight down the world's
  `-z` through an **orthographic** lens (`LensModel` mode `orthographic`, `docs/04-hardware` §4), so it is a drawing at
  a scale in metres and the path's shape is true; the **perspective** view is a pinhole (45 degrees) placed
  up-and-back from the path's own bounding sphere, so the path reads as motion through the room. The plan view's scale
  is chosen from the path's own extent plus `--margin` of it, so a 50 mm grasp and a 2 m carry are both filled.
  Both are `visualization.software.Camera`s, which is the point: a track is drawn through the *same* lens object a
  panel and a re-projection go through, and not through a plotting library's idea of a projection.
- **Colour is the step**, from `PATH_START_RGB` at the first point to `PATH_END_RGB` at the last, one segment at a
  time; the two ends are marked by a filled dot in their own colour. An **orientation tick** is drawn every
  `--ticks`-th point (`12` by default), `--tick-fraction` of the path's own diagonal long (`0.06`), along the tool's
  local `+z` — the approach axis, which is the one a grasp is read from.
- **The world origin is drawn** as a short three-colour triad so a path has a fixed reference, and the picture is
  captioned with the trial's name, its length, and the projection it was drawn at. Every panel-like picture here is
  one `Camera` and a list of segments; there is no z-buffer and there are no meshes, because a path is one pixel
  thick and cannot hide behind itself.
- **`track.json` is the picture as numbers** — the point count, the path's length [m], its straight-line displacement
  [m], its extent per world axis [m], where it started and ended [m], and, when the recording states its rate, its
  duration [s] and peak speed [m/s]. A picture a reader cannot check is a picture a reader has to trust.
- **`--video` writes the trail growing over every recorded frame**, one mp4 per view at the recording's own rate, which
  the stills cannot be: a grasp is a sequence, and a trail that grows over the frames shows the hand arriving, closing
  and lifting as one thing to watch. Measured, the video of a four-row trial is four frames and its segment count is the
  sum over the growing trails — `0 + 1 + 2 + 3` — and the stills beside it are still the rows `--steps` names
  (`tests/tools/test_track_from_recording.py`).
- **A recording with no pose channel is refused by name**, exit 3: the tool poses exist only when a run's export asked
  for forward kinematics (`tools/run_task.py --export-space ee`, `docs/10-export` §3), so the message names that flag
  rather than drawing an empty frame.
- **A trial is a world's episode**, so `--all` is every world's and not the first world's — the same reading
  `tools/video_from_recording.py --per-episode` gives a recording (§8), which is what lets the two tools be pointed at
  one run and agree on what its trials are. `--seed` finds a trial in any world, because a seed identifies a layout
  wherever it ran, and `--trial N` counts within one world and so is a statement about `--env`.
- `--list` prints the trials a recording holds — seed, outcome, length, world — which is what makes "the one that
  failed on seed 1043" a name a person can type.

## 13. The path in the picture it saw

The same path, drawn on the frame the camera recorded at that step: where the hand went, *in the picture it went
through*. This is the one part of the track that needs more than the file, and it is worth being exact about why.

**A recording states each view's lens and not its pose** (`CameraSpec.lens`, `docs/11-recording` §2). A lens is what
turns a direction into a pixel; a *pose* is what turns a world point into a direction, and the file does not hold one,
because a picture cannot be recovered from a lens alone and the file never claimed otherwise. So the pose comes from the
mount the **sheet** states — the measured pair as data rather than tier constants, since the tier carries no camera
(`docs/04-hardware` §13.1, `examples/configs/move-cup.yml`) — resolved through
`hardware.sensors.camera.camera_mounts` from the camera's own entry, which is why the manifest records every field of each
(`docs/11-recording` §2):

- a mount whose `bind` is the arm's `ee_body` (`export.episode.ArmSpec.ee_body`) is placed by the **recorded tool
  pose** of that step — the wrist camera is this one, which is why a wrist frame needs nothing but the file;
- a mount fixed in the world (`bind` is `None`, the entry states `bind: world`) is placed by its own transform **in the
  environment's frame, moved by that environment's own origin** (`env_origins`, `docs/11-recording` §7). A world-fixed
  camera's prim
  is a child of the *environment* while every recorded pose is a *world* pose, so without it the two are in different
  frames: projecting a recorded trial through the mount with and without the origin (this tool's own `placed_camera`,
  the same poses and the same lens) puts the trail at v = 736..772 px on a **270-px** frame — **466 px below its bottom
  edge** — against v = 61..70 inside it. A recording that predates the field is drawn as if the world's origin were the
  environment's and **says so** in `track.json` and on stderr, because a still that is silently shifted is worse than
  one that is admittedly shifted;
- a mount on any other body is **refused by name**, because that body's pose is not in the recording and a camera
  placed by a guess draws a plausible picture of the wrong place.

The lens is the **recording's**, not the mount's: a run states its frames' lenses and may have stated a fisheye where
the sheet's entry states a pinhole (`docs/02-tasks` §3.5), and a re-framed camera drawn at its old optics would put
the path in the wrong pixel.

- **The trail is drawn up to the step it is drawn at** — a picture at row 150 shows where the hand had been by then,
  not where it was going to go; `--whole-trial` draws the whole path on every frame instead, which is the comparison
  form. A still is one row of one view, or all of them tiled (§14).
- **`--steps N` takes N rows spread evenly through the trial** and `--step K` one exact control step, the same two
  flags and the same meaning as `tools/saliency_from_recording.py` (§10), because "which rows of a trial" is one
  question and it should not have two spellings.
- **A wrist still is mostly the frame, and that is the mount and not the drawing.** The wrist camera's optical centre
  stands at ``eye`` ``(0, 0, 0.0084)`` — **8.4 mm** along the hand's `+z` from the tool point — and looks the same way
  (the shipped `wrist` entry, `docs/04-hardware` §13.1), and a trail *is* the tool point: at the row that point belongs
  to, its depth is negative and a pinhole has no pixel for it — measured, with the mount placed by that row's own
  recorded pose (`tests/tools/test_track_from_recording.py`). A wide lens on the view, or the frames of the
  world-fixed scene camera, is what shows a trail; a still that drew nothing is **written anyway and reported**, with
  its `segments` in `track.json` and a line on stderr, because a camera the trail never enters is a fact about the
  geometry rather than a failure of the encode. One point is a dot and never a segment, so the count is read together
  with that still's `trail_points`.
- **Three things make the track visible, and each answers a way it was not.** A path drawn on a camera's frame is an
  overlay on a *photograph*, and the first version of this tool was reported as "not visible most of the time", which is
  the same fault three times over:

  * **A dark outline under every stroke** (`OUTLINE_RGB`, two pixels wider than the line). The scene is a light grey
    table under a white cup with a black arm across it, so a green line reads on the table and vanishes on the cup; the
    outline is a constant no scene can match, and the line is therefore two strokes rather than one. The same applies to
    the orientation ticks and to the dot at each end.
  * **The panel is enlarged before anything is drawn on it** (`--scale N`, default 2). The mounts record 480x270, and
    the whole 0.8 m path of a trial is about **20 px** across such a frame: the motion is mostly *along* the scene
    camera's view direction, so what is left on the picture is a short curve whatever the code does. The recorded frame
    is resized and the lens is the same optics on the larger grid (`LensModel.at_resolution`), so the field of view does
    not move and the trail is drawn at four times the pixels rather than in a different place.
  * **A plan view of the whole trial is pasted into a corner** of every still and every video frame (`--inset`, at
    `--inset-scale` of the shorter side). This is the part that does not depend on where the camera was pointing at all:
    the wrist camera looks down the very axis the tool travels, and no choice of lens fixes a camera that was aimed
    away. The inset is fitted **once**, on the whole trial, while what is drawn in it is the trail so far, so the trail
    grows inside a picture that does not move — framing it per frame would rescale the inset as it grew and turn a
    straight line into a wobble. A panel too small for the inset is written without one rather than refused
    (`visualization.track.MIN_INSET_SIDE`).
- **The line's width is a fraction of the panel and not a constant** (`stroke_width`: a ninetieth of the height, the
  marker at each end twice that), because these pictures are drawn at 270 and at 540 px and a line that reads at one is a
  hairline at the other. `tests/visualization/test_track.py` measures both: the ink a horizontal path covers is its own
  stroke width, at either height.
- A view the recording kept no frames of for that world is refused rather than drawn from another world's picture
  (`Recording.frame_axis`), and a recording with no colour frames at all is refused with the tool naming `--video`.

## 14. Every view of one step as one picture

`visualization.software.grid`, used by `tools/track_from_recording.py --stills` and by nothing else yet. `side_by_side`
lays panels out in one row, which is the right picture for two views and an unreadable one for six; `grid` places them
`ceil(sqrt(n))` across and as many rows as it needs, with the same dark seam `side_by_side` uses and a cell that is not
filled left at the background rather than padded with a copy of a neighbour.

- The seam is what makes it a comparison rather than one very wide picture, and it is the *same* seam width in both
  layouts, so a two-view grid and a two-view panel are the same picture (`docs/07-visualization` §8's `panel.mp4`).
- A grid is written only when there is more than one view, for the reason a panel is: one view tiled into a grid is
  one view with a border.
- **Still to write here**: the plan and perspective views draw the path and the world origin, and no scene geometry —
  the table, the cup and the robot are in `tools/render_video.py`'s scene and in the frames (§13), not in a tool that
  reads only a recording. The chart of a run's *statistics* (§7) is still not drawn.

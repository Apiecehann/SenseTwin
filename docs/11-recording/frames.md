# 11 Recording — frames, and what an episode is

## 4. Frames: one switch, two measured costs
A colour frame is stored one of two ways, and the choice is the caller's:

| `frame_encoding` | Stored as | Measured | Buys |
|---|---|---|---|
| `jpeg` (default) | rerun's `EncodedImage`, libjpeg q90, 4:4:4 | **25.7 kB/step** | a run whose recording is minutes long and tens of MB |
| `raw` | rerun's `Image`, the renderer's own bytes | **391.1 kB/step** | a frame bit-identical to what the camera produced |

Both cost the same to log: **3.71 ms/step** for JPEG against **3.46** for raw, over 300 frames of 480×270 with 40
scalar channels per step. Raw's 391.1 kB/step is 388.8 kB of pixels plus the SDK's own
overhead, so **rerun does not compress an image buffer**: a 660-step run with two views is about 0.5 GB raw and about
34 MB as JPEG. JPEG's price is one lossy hop, paid when a frame becomes something else; the round trip through it is
within **8 of 255** per pixel on a synthetic frame.

The encoding is **declared in the schema**, and the reader checks what a file holds against what it says: a frame
stored raw where the schema promises a JPEG is refused rather than decoded as one. Depth is always the renderer's
float32 plane in metres, is off unless a task's camera declares it, and reads back exactly.

Only **one environment's** frames are written by default — `env_index` — and the frames are read for every environment
regardless, so this chooses the world in the recording, not the work it costs. Views are the task config's own sensor
entries that carry a picture: its **cameras** (`tasks.cfg.SensorsCfg.views`) and its **pads** after them
(`tasks.cfg.SensorsCfg.pad_entries`), each in the order the entries state them. A pad's frame is its own renderer's
picture and not a camera's (`docs/04-hardware` §14.6), so what a run's camera backend is has no bearing on whether a pad
is in the archive; what leaves the pads out is `--no-camera`, which builds no camera and keeps no picture at all.

**The frame is read before the step and written after it, and it is the same frame an observation holds.** A camera
renders when its data is read, and a row describes the state the step *started* from — so the frames are read before
`env.step` (one read per control step, outside any CUDA-graph capture) and written against the row the step then logs.
Reading them after the step attaches the *next* state's frame to this row: a dataset whose pictures lead their states by
one control step, invisible in the numbers. A task that *observes* the same view reads it inside the observation manager
instead, which is why that term makes its stage eager (`docs/02-tasks` §3.5); either way a read renders only where the
scene has moved on since the last one, so both see the same frame.

**A pad's picture is read after the step and carried to the next row**, and that is the same instant the sentence above
names: the state it is read in is the state the next row starts from, which is the state a camera's frame is read in, so
a row's pictures are one instant however they were drawn. The read is placed there and not before the step because a
pad's read is a ray cast on the run's own timeline, and one taken before `env.step` changes what the step does — a
picture may not change the run it is a picture of.

**Every environment's frames can be written instead** (`--video-env all`, `RunSchema.frame_envs`), and that is what a
dataset needs rather than a viewer: its episodes come from every environment, LeRobot wants a video for each, and one
world's frames leave three quarters of a 4-environment collection without one. **Each world gets its own entity** —
`cameras/<view>/env_<k>/image` — because rerun cannot log a batch of images on one entity (`rr.Image` takes a 2-D or
3-D array and refuses a stack of frames), and it puts each world's camera under its own name in a viewer's tree. The
single-world path (`cameras/<view>/image`) is what one world's frames are written to, so an ordinary recording is
unchanged. The cost is one encode per world per step, the 7.4 kB a rendered frame weighs times the number of worlds: 4
worlds is ~30 kB/step and 64 is ~0.5 MB/step. A recording that holds more than one world's frames is **colour only**:
depth is a plane per pixel and would be a second image per world for no question this repository asks.

**What it costs on a real run**, 4 environments, both views, two runs each way, seed 5:
**110.6 ms** per control step with the frames and **102.8** without them — **3.9 ms per camera per step** for reading,
encoding and logging a frame, 7.6 % of the loop. The same two runs on disk are **8.39 MB** for 302 steps against
**3.50 MB** without frames, which splits into the run's 41 channels at about **11.6 kB/step** and a real 480x270 frame
at about **8.1 kB** — the 25.7 kB/step above is a synthetic noisy frame, so that figure is an upper bound and a rendered
scene compresses about three times better.

## 5. An episode is a run of rows, not a range of steps
`episodes/row` counts each environment's rows since its last episode ended, so the rows of one episode are the rows
whose index counts `0, 1, ...` and its length is decided by the recorder that counted the steps, not by arithmetic on a
boundary. The closing is one line on `episodes/event` at the row it ended on, carrying the environment, the episode
index, the length, the outcome and whatever else the caller attached — one entity rather than five, and JSON so an
environment index stays an integer rather than becoming a float.

**The length is checked, not trusted.** `log_episodes` refuses an event whose length disagrees with the rows logged for
that environment since its last episode: a dataset's actions are paired with its states by that count, and a recording
off by a step produces a policy that lags, the one error nothing downstream can see. It also refuses an environment
closing twice with no rows between — an episode is a run of rows, so it cannot hold none.

Runs no episode claims are **counted and named** in the manifest rather than hidden: the settle window at a scene
build, a buffer discarded between waves, and a run cut off mid-episode all leave rows behind. It reports steps,
environment-rows (steps × environments), claimed rows and orphan rows — two different units.

**What `run_task.py` attaches is what names a trial.** Beside `steps`, `total_return` and `first_success_step`, the
closing line carries `seed` and `trial` — the trial's own seed and its index in the run's plan (`runtime.trials`) — and
`terminated` and `truncated`. The first two are how `tools/video_from_recording.py --per-episode` names a video
(`seed-001043-failed-panel.mp4`), and the last two are what separates an episode that ran its horizon out from one a
termination term ended early: `success` is itself a termination term here, so the two are read together and a latched
predicate wins (`visualization.gallery.outcome_of`). A recording written before this carries neither, and a gallery says
so rather than inventing a seed (`docs/07-visualization` §8).

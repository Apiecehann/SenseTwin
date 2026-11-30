# Module 08 — one collection, several looks, one dataset each

## 7. A pipeline is a file, and the tool only orders it

A study that varies a *look* — the appearance seed, the camera placement — does not need several physical collections:
a control step costs **86.8 ms** and a drawing of one **2.18 ms** (`tests/integration/test_pose_replay.py`), so the
trajectories are collected once (`--no-camera`: no sensor is built at all, §12 of `docs/02-tasks`) and each variant is
drawn from the recorded poses (`docs/11-recording` §13). `runtime.pipeline` is that chain as a file, and
`tools/collect_variants.py` runs it:

```
python tools/collect_variants.py --config examples/collect-variants/collect-variants.yml
python tools/collect_variants.py --config ... --plan     # print the chain, run nothing
```

```
task: ../configs/move-cup.yml      # the scene, resolved relative to THIS file
sensor: ../configs/sensors.yml     # the role of each camera the run declares and a drawing rebuilds
episodes: 4                        # the physics draw: one number for the whole pipeline
num_envs: 4
seed: 3
variants:
  - seed: 7                        # an appearance seed: the same seed is the same look
  - name: scene-closer             # a tag, so a reader can name the difference
    seed: 7
    camera:
      - view: scene
        eye: [1.35, -1.15, 1.15]
export: ../configs/export.yml      # omit it to draw the variants and write no datasets
out: ../../runs
```

`examples/collect-variants/collect-variants.yml` is that sheet with the two appearance seeds and no camera move; the
`scene-closer` variant above is written out in it as a comment, because a third variant of the same collection is what
the second axis costs.

* **Three steps, each the tool that owns it**: `tools/run_task.py --no-camera` collects once,
  `tools/replay_render.py` draws one variant per appearance seed, and `tools/convert_run.py` writes one dataset per
  variant's own recording — not the collection's, because the numbers are the collection's rows and the pictures are
  that variant's. The driver computes nothing: it decides the order and the arguments, so every step can be run by hand
  with the same arguments and `--plan` prints exactly them.
* **Every path in the file is relative to the file.** A sheet and the files it points at travel together, and a path
  resolved against the working directory breaks the moment the study is run from anywhere but the repository root.
* **A variant's `camera` is an eye per view**, in the frame that view's mount is fixed in (`docs/04-hardware` §13), and
  only the eye: the aim and the roll stay the task sheet's, so a variant changes where a camera *stands* and not what it
  is pointed at. The driver writes the variant a **task config** — a copy of the pipeline's own sheet with the camera
  entry's `eye` set in its `sensors:` block (`docs/02-tasks` §13) — because a placement is a field of the sensor the task
  defines and a role is not a place to put one; the sensor file states roles and is handed to the same step unchanged. A
  variant that moves no camera is handed the task sheet itself and no file is written for it.
* **A drawing keeps every world's frames**, always. A dataset carries one video per *episode* and a collection's
  episodes are spread across its environments, so a replay that kept one world would produce a recording most of whose
  episodes have no picture — which the export refuses by name (`docs/11-recording` §4).
* **Measured on this repository's own example** (`examples/collect-variants`, four episodes in four environments,
  seed 3): the collection wrote **268 rows, 0 frames**; each of the two variants wrote **268 rows, 2144 frames** — the
  same trajectories — and their datasets' HDF5 images differ by **3.57-3.72 of 255 mean** on the scene view (72 % of
  pixels identical) and **2.54-3.60 mean** on the wrist view (11-16 % identical), which is the look and not the
  physics. `tools/collect_variants.py --plan` prints the chain without a GPU, which is what
  `tests/runtime/test_pipeline.py` asserts.
* **A run of the pipeline says what it did** in `<out>/variants.json`: the collection's directory, then one entry per
  variant with its tag, its seed, the cameras it moved, its run directory and its dataset's directory. The driver
  writes no other file of its own — a variant's task config is temporary, because a run directory that states its own
  scene does not need the file that stated it.
* **One tag per run, and the pipeline refuses two variants with one.** A run directory is `<timestamp>_<tag>`
  (`docs/05-logger` §1), so the tag is what identifies the run a step made; two variants sharing one would overwrite
  each other. `--only TAG` draws a subset of the variants and still collects once.

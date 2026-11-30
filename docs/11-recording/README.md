# 11 Recording — the archive, its frames and its readers

Code: [`recording/`](../../recording)

Owns the one file a run writes and everything reads afterwards: the **schema** (what each entity path means), the
**recorder** (the only writer), and the **reader** (a file back as numpy). It owns the *storage* of a frame, and the
*storage* of where the scene's bodies were, which is what makes the physics and the pictures separable afterwards (§9);
the recorder is fed and reads no sensor. State: implemented, wired into every run, converted into the export layer's
episodes, and read by an analysis' own diagnostics — 104 tests of its own (`python -m pytest tests/recording -q`), numpy
plus the rerun SDK. A training dataset is derived from one (`docs/10-export`), and so is anything watched or measured
later. Depends on `docs/02-tasks`, `docs/04-hardware`, `docs/07-visualization` and `docs/10-export`, numpy and the rerun
SDK.

| § | Subject | File |
|---|---|---|
| 1 | One file per run, and it is the archive | [archive.md](archive.md) |
| 2 | The schema is an interface, so it is stated once | [archive.md](archive.md) |
| 3 | A step is a row | [archive.md](archive.md) |
| 4 | Frames: one switch, two measured costs | [frames.md](frames.md) |
| 5 | An episode is a run of rows, not a range of steps | [frames.md](frames.md) |
| 6 | Reading it back: what the SDK does that a reader has to know | [reading.md](reading.md) |
| 7 | The conversion | [reading.md](reading.md) |
| 8 | Diagnostics: what an analysis reads | [diagnostics.md](diagnostics.md) |
| 9 | The scene's own poses: what a recording holds to be drawn again | [replay.md](replay.md) |
| 10 | Drawing a recording again: `tools/replay_render.py` | [replay.md](replay.md) |
| 13 | Drawing a collection that kept no camera | [replay.md](replay.md) |
| 14 | Native-resolution presentation | [presentation.md](presentation.md) |
| 15 | Physical task presentation traces | [Physical videos](physical-videos.md) |

# 07 Visualization — watching a run

Code: [`visualization/`](../../visualization)

Owns **watching a run**: the three viewer backends, the videos a recording is turned into, the schematic a state-only
run is drawn as, the re-projection of a recorded frame through another lens, the weight a model put on the pixels it
read, a trial's path through the world, and debug draw.
State: the viewers, the derived video, the state-drawn panel, the re-projection, the per-pixel weight and the tool
track all work; debug draw is wired but nothing registers a marker.
Depends on `docs/01-dependencies`, `docs/04-hardware` (the mounts a panel projects through, and the frame reader),
`docs/11-recording` (the file the frames come out of), `docs/09-policy` (the model a weight is of).

| § | Subject | File |
|---|---|---|
| 1 | What there is to watch | [watching.md](watching.md) |
| 2 | What a viewer draws | [watching.md](watching.md) |
| 3 | The three visualizer backends | [watching.md](watching.md) |
| 4 | What makes a viewer draw: `is_rendering` | [watching.md](watching.md) |
| 6 | Debug draw: `VisMarkerRegistry` | [watching.md](watching.md) |
| 7 | Watching a run, stage by stage | [media.md](media.md) |
| 8 | What a run's frames and states become | [renders.md](renders.md) |
| 9 | What a frame is for | [media.md](media.md) |
| 10 | A model's weight on the pixels of its own input | [saliency.md](saliency.md) |
| 11 | Five ways to weigh a pixel | [saliency.md](saliency.md) |
| 12 | A trial's tool path | [track.md](track.md) |
| 13 | The path in the picture it saw | [track.md](track.md) |
| 14 | Every view of one step as one picture | [track.md](track.md) |

| 15 | Inspecting RGBD, point clouds and force | [multimodal.md](multimodal.md) |
| 16 | Inspecting online pouring and audio | [audio.md](audio.md) |

| 17 | Matched expert/model trajectories | [comparison.md](comparison.md) |

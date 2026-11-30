# 10 Export — the dataset limits

## 8. Dataset limits
* **Camera frames reach every copy, and cost the most disk in the two that keep them exact.** Frames are a camera's
  (`docs/04-hardware` §4) and live in the run's recording (`docs/11-recording` §4); all three formats carry them (`§5`),
  so training reads pictures from whichever copy it has (`docs/09-policy` §7a). LeRobot's is the small one — one mp4
  per view per episode — and HDF5's and Zarr's are the same pixels uncompressed, which is 23 MB for a 30-step episode
  of two 480x270 views against that mp4's few hundred kilobytes. A camera group a task *observes* is refused as state
  by name (`runtime.record.blocks_for_groups`): an image has no one column per channel.
* **A dataset's videos are the rgb frames the recording kept.** There is no depth and no second camera tier in a
  dataset, and a multi-world recording is colour only.
* **A dataset is a directory.** Moving it is `cp`; there is no `huggingface_hub` upload, no dataset registry and no
  sharding.
* **Every recorded episode is written.** There is no resampling and no episode filtering; selection is a reader's job.
  The train/validation split is the training stage's (`policy.data.Samples.split`), by episode, and the views likewise:
  a copy carries every camera the collection rendered and a training run reads the ones it names
  (`docs/09-policy` §7a).
* **The export direction is joints -> tool pose.** Inverse kinematics is not applied: turning an EE action back into
  joints is cuRobo's (`hardware/planning/`).
* **A dataset holds one robot's numbers.** The recorder's action-column layout assumes arm-first-then-gripper, which is
  what `tasks/move_cup/cfg.py`'s `ActionsCfg` declares. A bimanual task supplies its own `EpisodeRecorder`; the exporter
  needs one `ArmSpec` per arm.
* **A reader returns the actions as coded, in the space they were written in.** A `relative` dataset is decoded against
  its chunk's starting state by `export.decode`, which needs the episode's own state vector, present in every copy.

# 10 Export — the three layers as a file

## 9. One file states the three layers

Which format, which space and which representation are three *independent* choices (§1) and the combination is the
artefact — so a run's statement about them is one statement, and it lives in a file like the other statements a run is
made of: the task's (`docs/02-tasks` §6) and the camera half (`docs/04-hardware` §4). `export/config.py` is that file.

```
formats: [hdf5, lerobot]                 # one dataset per combination, under <run>/datasets/
spaces: [joint, ee]                      # which numbers describe the robot
representations: [absolute, relative]    # what each action is written relative to
chunk_size: 8                            # what `relative` anchors on [control steps]
```

- **Every field is optional, and a field left out is the tool's default.** The defaults are HDF5, the joint space, the
  absolute representation and a chunk of 1 — the same values the tools' own flags default to, so a file that names one
  field is a run that changes one thing.
- **An empty `formats` is refused, not treated as "nothing".** A formats list with nothing in it is an export that
  writes no dataset, which is `--export` not given rather than a config that says so; the same holds for `spaces` and
  `representations`. A *file* that states `formats` is asking for datasets, and a file that does not is not.
- **A field the file names may not also be given as a flag.** `tools/run_task.py --export-config FILE` refuses the pair
  by the field's own name — "one setting, one home", the rule the task config and the sensor file already follow — so
  the two sides split cleanly: a study's sheet holds what is the same for every collection and the flag holds the
  difference for one. The flags' own defaults are `None` rather than a value, which is what makes "not stated"
  distinguishable from "stated as the default".
- **The names are the registries' own.** A format is one of `export.writers.WRITERS`, a space one of
  `export.spaces.ActionSpace`, a representation one of `export.representations.ActionRepresentation` (§3, §4, §5). A
  name none of them carries is refused where the file is read, with the ones that exist, so a typo is a message rather
  than a dataset that turns out to be missing.
- **What the file does not say is what the *run* is, not what the dataset is.** `--export-successful-only` and
  `--export-limit` select episodes out of a recording and `--out` chooses where a conversion writes; none of the three
  is a property of the export's shape and none is in this file. The dataset's own manifest records the selection the
  run made (§6), so two datasets built from one recording are still distinguishable a year later.
- **The observation surface is not in this file, and it is not on a command line either.** Which groups a recording
  carries is the *task config's* statement (`docs/02-tasks` §3), which camera views exist is its `sensors:` block's
  (`docs/02-tasks` §13), and which of them a run carries and observes is the *role file's* (`docs/02-tasks` §6a) —
  whether those frames are then *kept* is the run's own `--video`/`--video-env`
  (`docs/11-recording` §4), which is what a two-step collection turns off. So a dataset's observation columns and its
  pictures follow from the sheets a run was already defined by: a conversion re-reads a recording, and a recording holds
  the surface its task was written as (§6b). An export config that could name a group would be a second home for the
  study's independent variable.

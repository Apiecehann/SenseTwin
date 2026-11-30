#!/bin/sh
# Re-derive datasets from a run's own recording, with no simulator in the path: the recording is the input.
#
# The run directory is named in place of the placeholder - collect one first (`examples/collect-hdf5`) - and `--space`,
# `--representation` and `--chunk` are independent of what the collecting run exported, which is what makes one
# recording several datasets.
#
# `--export lerobot` writes one mp4 per view per episode beside the rows, so it needs a picture of *every* episode: a
# collection that kept one environment's frames (the default) is refused by name, and `--video-env all` is what records
# them. HDF5 and Zarr carry no frames and do not care.
#
# The three layers come from `examples/configs/export.yml`, the same sheet `examples/collect-hdf5` passes: one file
# states what the study's datasets are, and both tools read it, so a re-conversion of a recording and the collection that
# made it produce the same directory names. `--export hdf5` is this tool's own (`--export`, not `--export-config`) and is
# what asks for a dataset at all.
#
# `--successful-only` is written out as `--no-successful-only`: this re-derives the whole recording rather than the half
# of it whose task predicate latched. `--limit` and `--out` are the two parameters this run has no value for, which is
# what their absence says - every episode, and the datasets directory beside the recording.
python tools/convert_run.py runs/<task>/<collect-run> \
    --export hdf5 \
    --export-config examples/configs/export.yml \
    --no-successful-only

#!/bin/sh
# Read one dataset back through every format it claims, and measure it: the round trip is what says the writers and the
# readers agree, and `--out` is where the measurement is written for a later comparison.
#
# The dataset is named in place of the placeholder - a collect run writes it under `<run>/datasets/`, or `convert_run.py`
# re-derives one from a recording with no simulator.
python tools/diag_formats.py runs/<task>/<collect-run>/datasets/joint-absolute/hdf5 --out runs/format_measure

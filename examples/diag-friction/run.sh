#!/bin/sh
# The friction the solver integrates, off the built model and the MuJoCo geoms, at the task's own configuration.
#
# `--friction 1.0` is worth knowing about: 1.0 is Newton's default, so an experiment at 1.0 measures the default rather
# than a choice, and a contact pair resolves to the larger of the two materials' coefficients.
#
# This is the one example whose invocation carries no flag, and deliberately: both of the tool's parameters
# (`--friction`, `--condim`) are unset here, and unset means *the task's own* constant rather than a number this script
# would have to keep in step with the task. Writing either one out would be a different measurement - of a friction
# stated twice, in two places - so the absence of the flag is the statement, and it is what the report's "configured
# objects" line prints.
python tools/diag_friction.py

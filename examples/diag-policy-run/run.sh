#!/bin/sh
# How far a recorded run got: the object's distance to its goal at the end and at its closest, per episode, read out of
# the observation columns the run already wrote - no simulator, and no line of code in the environment.
#
# The columns are the **privileged** group's, which a collect run records without being asked: the recording carries
# every state group the task config declares (`docs/10-export` section 6b). `--object` names the object's own term,
# whose default is this family's cup. The dataset is a collect run's, named in place of the placeholder.
#
# `--quiet` is written out as the value this run does not take, so the per-episode table that is the point of the tool
# is printed; `--json` is the one parameter it has no value for, and its absence says the report is not filed.
python tools/diag_policy_run.py runs/<task>/<collect-run>/datasets/joint-absolute/hdf5 \
    --object privileged.cup_pos_in_base \
    --no-quiet

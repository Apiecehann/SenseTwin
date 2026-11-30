#!/bin/sh
# Mass and inertia the solver integrates, against density times collision-mesh volume, for every body of the built
# model. Two environments, because the check that matters is that the per-world bodies agree.
#
# It exits 1 on a bad mass or inertia, and the per-build `negative mass` warning from the asset is a known false
# positive rather than a finding.
python tools/diag_mass_props.py --num-envs 2

#!/bin/sh
# The lattice pad the tactile sheets run: an isotropic grid over Taccel's own Franka dimensions.
#
# A pad is normally an asset converted from what a fabricator wrote (`examples/pad-asset`), because a tetrahedralisation
# is data. A lattice is not data: it is a cell size and a count, so the asset states eight numbers and
# `hardware/sensors/pad.py` builds 3,920 particles and 14,580 tets from them. Every size below that is not the cell is
# Taccel's, and is held exactly: the 40 mm contact face, the 5.9253 mm thickness, the 2.9713 mm shoulder the stem narrows
# from, and the 33.9134 mm mounting face behind it.
#
# `--cells 27` is the one number that is a choice: it makes the in-plane cell 40/27 = 1.4815 mm, which divides the
# thickness into four layers and is cubic to 0.30 % — 40 mm and 5.9253 mm are in the ratio 6.75, so a cubic cell cannot
# divide both exactly, and 27 is the finest count that keeps the error under a percent without a 27,225-particle pad.
# A study that wants a finer gel states a bigger count and re-points a sheet at the new name.
python tools/pad_lattice.py \
    --name franka_pad_lattice \
    --out assets/pads \
    --cells 27 \
    --side-mm 40.0 \
    --thickness-mm 5.9253 \
    --shoulder-mm 2.9713 \
    --mount-mm 33.9134 \
    --layers 2,2 \
    --marker-side 8 \
    --marker-mm 26.6

#!/bin/sh
# A gel pad pressed in Newton and drawn: the depth plane one press produces, and what one frame of it costs.
#
# The pad is the asset this repository ships — the lattice at `hardware.sensors.pad.PAD_LATTICE_CELLS`, 675 particles
# and 1,960 tets, cut from Taccel's own Franka dimensions. The press is `2 mm`, driven over 30 control steps at
# `1/2400 s` a substep with a kinematic box, and the default solve indents the coat **0.0562 mm**: the contact spring
# (`GEL_CONTACT_PRESSURE`, stated per unit area) carries all but a twentieth of the **0.5 mm** overlap the closed
# standoff makes, which is why that number and not the push is the one a study fits against a real sensor.
#
# `--cost-repeats` is how many frames the ray cast is timed over, with the device synchronized around the loop. `--mlp`
# and `--reference` are left at their own empty defaults: a colour frame is a *residual against a reference photograph*
# and this repository ships neither a checkpoint nor a picture, so what is written here is the sensor's own output — the
# depth plane — on the grid's own 3 mm clip. Point the two at a Taccel checkout's `n2rgb.pth` and `6k_ref.png` to draw
# the colour beside it.
#
# **`--cast-at` is what the rays meet.** `coat` is the tier's own and what every number in `docs/04-hardware` §14 was
# measured with: a cast at the elastomer's contact face, refitted to the solver's vertices. `shapes` casts the same rays
# at the **model's own shapes** — the object a camera standing inside the gel would see (§14.9) — and the indenter then
# has to be driven *past* the contact face to be inside the gel at all: this 2.0 mm press ends the box's face exactly on
# the contact face, where a plane cast at it is the zeros a pad at rest reads, and `--push-mm 3.0` is the value that puts
# a millimetre of it inside. The tool prints the other cast's plane beside the one asked for either way, because the
# number that says whether casting at the object bought anything is their difference.
python tools/diag_tactile.py \
    --pad franka_pad_lattice \
    --cast-at coat \
    --out runs/tactile \
    --push-mm 2.0 \
    --frames 30 \
    --dt 0.0004166666666666667 \
    --cost-repeats 20 \
    --device cuda:0 \
    --mlp "" \
    --reference ""

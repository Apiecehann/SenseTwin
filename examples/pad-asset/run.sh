#!/bin/sh
# The pad asset the repository tracks, rebuilt from the Taccel checkout it came from.
#
# Taccel fabricates a gel pad into a binary legacy VTK (the tetrahedral body) plus a pickle (the glued mask, the coat
# mask and the marker barycentrics, as `pyvista` arrays). This converts that pair into `assets/pads/<name>.json`, which
# is what `hardware/sensors/pad.py` reads: one index space, text, and 15,872 bytes for this pad.
#
# `--name` is what the asset is called — it is the file stem and the name a tactile sensor entry states. `--out` is the
# directory the tracked assets live in, and a conversion of the same source into it is byte-identical, so this command
# is also how the committed file is checked.
#
# The source is the `1e-05` pad of the three Taccel ships for the Franka: 98 vertices, 232 tets, 55 glued, 43 coated,
# 64 markers, 5.9253 mm thick, 1600 mm2 of coat. The `1e-07` and `1e-09` pads are the same geometry meshed finer
# (239/5215 vertices), and a soft body at 5215 vertices is not something to run at this framework's world counts.
python tools/pad_asset.py \
    thrid-party/Taccel/assets/robots/franka_description/meshes/visual/pad_maxv=1e-05.vtk \
    --name franka_pad_1e-05 \
    --out assets/pads

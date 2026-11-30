#!/bin/sh
# Does every declared asset set compose offline? One set is named here; drop the name to check them all.
#
# It walks each root layer with `pxr` and separates a physics or geometry dependency that is missing from the cache
# (a problem, exit 1) from a render-only one such as `OmniPBR.mdl` (a warning). `--strict` makes the warning a failure
# too, which is what a release check wants and what this example does not use, because the cups' missing MDL resolver
# is known and does not affect physics - so the flag is written out as `--no-strict` rather than left to a default.
python tools/asset_closure.py --no-strict cups

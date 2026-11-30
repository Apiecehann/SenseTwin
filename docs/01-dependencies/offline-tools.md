# 01 Dependencies — optional offline tools

## Optional offline Clatter CLI

The source revision, Linux release hashes and build SDK for the optional Clatter
experiment are declared in `deps/pins.py:CLATTER_RELEASE`.
It is not installed by the Python dependency installer. The release CLI cannot
accept a seed, so the example builds a minimal .NET 8 executable from the pinned
Core sources and the repository's entry point (docs/04-hardware §16).
The upstream source is read-only. Clatter uses the Hippocratic License 3.0,
not the visual assets' CC0 license.

## Offline inspection plots

Matplotlib >=3.10.3 is carried by IsaacLab and declared for the offline multimodal
inspection plots (docs/07-visualization §15). It is never installed separately.

## Optional ObjectFolder and FluidSound sources

`deps/pins.py:AUDIO_SOURCES` declares exact upstream revisions and per-file
SHA-256 values for ObjectFolder's audio demo and the FluidSound CPU renderer.
`tools/audio_assets.py` verifies a supplied cache or fetches those exact files,
then optionally builds FluidSound with CMake >=3.16, C++11 and Eigen 3.4.
These native build prerequisites are optional system dependencies; the Python
installer does not install them. NumPy, SciPy, Torch and Matplotlib reuse the
platform's existing declared versions. No independent Python environment is created.
ObjectFolder uses CC-BY-4.0; FluidSound uses MIT. Both source exports keep their licenses.
See docs/04-hardware §17 for the signal and validation scope.

## Optional Blender liquid reference

`tools/refine_liquid.py` uses an explicitly supplied Blender executable for
FLIP and Cycles. `deps/pins.py:BLENDER_LIQUID_MIN_VERSION` states the supported
floor for the USD importer and material interface; this optional executable
is not installed by the Python dependency manager. The worker checks the
running Blender version and records it with its output. It does not import
`bpy` into the simulation environment. This path is separate from online MPM
and OVRTX (Module 02 §22.1).
The PBF reference (Module 02 §22.3) uses the already declared Warp dependency
in the project environment; Blender handles its surface meshing and rendering.

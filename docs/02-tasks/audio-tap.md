## 18 Supported-specimen tapping

`OSL-AudioTap-Warp-v0` declares the shared factory workbench, Franka robot,
OVRTX scene camera and contact sensors in its Python task configuration.
Run it by task ID, or through `tools/audio_suite.py --task tap --camera`;
there is no separate tap YAML. Camera-free collection still uses `--no-camera`.

The tap reference uses a chamfered cylindrical metal striker and a freely moving
wooden specimen on two stationary rails. The rails meet a fixture base that
rests on the table. The specimen is neither kinematic nor welded to that base:
contact transmits the strike and its support reactions. The robot grasps,
transports, strikes three times and withdraws through its normal joint actions.

`tasks/audio_physical/tap_geometry.py` states dimensions in metres and nominal
densities in kg/m3. Closed convex meshes define both visible and collision
surfaces. Their volume integrals determine mass, centre of mass and inertia;
Newton reads the authored mass properties. The density parameters are explicit
modelling assumptions, independent of the scanned surface maps.

This is a rigid contact experiment. It resolves the specimen's gross motion
and support contacts, but does not resolve elastic vibration modes or calibrated
wood/metal acoustics. Contact gains remain numerical solver settings. Texture
normal/displacement maps do not change collision geometry or material stiffness.

`deps/newton_audio_tap.py` integrates solved striker/specimen normal load over
solver substeps. At each control observation the task records normal impulse
(N s), peak load (N), loaded duration (s), vertical approach speed (m/s),
cumulative impulse (N s) and specimen speed (m/s), alongside the original state.
These are substep aggregates, not a stored audio-rate force waveform.
An impact needs measured load, downward approach and rearming after separation;
resting contact and an air stroke cannot count. Success also needs withdrawal
and a settled, supported specimen. The reference controller reacts to the
measured contact event, including a contact that ends before the control sample.

`tests/deps/test_audio_tap_meter.py` checks mesh mass properties against analytic bounds
and contact aggregates against known substep loads. `tests/tasks/test_audio_tap.py`
checks the event/withdrawal and support predicates independently of the motion
schedule. Full robot trials are still required after geometry/control changes.

The stage draws ambientCG Metal027 and Wood001 maps imported with
`tools/import_audio_materials.py` (Module 03 §9). Colour, OpenGL normal,
roughness and available metalness maps have separate colour-space treatment.
The original factory and wooden table remain; the task camera frames pickup,
the supported specimen and the hand at close range. Rendering and physics use
the same model dimensions; cosmetic decoration cannot alter task acceptance.

The fixture has a bevelled base and cylindrical support rails. Its fastener heads
are visual details outside the strike area. The striker uses smooth side normals,
and the board's surface grain follows its long axis. A task-specific area-light
rig illuminates the workpiece from the side, with weaker fill and factory ambient
light. These changes are authored on the shared factory stage; placement (§19)
also uses this light rig. Other tasks keep their original cameras and lighting.
Surface maps do not supply acoustic labels.

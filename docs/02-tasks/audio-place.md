## 19. Released placement on a disc

`OSL-AudioPlace-Warp-v0` refines catalogue entry 02. It reuses the cube/plate
reset distribution, joint actions and scripted pick/place controller (§9).
Its Python configuration owns the factory, OVRTX camera and contact sensors;
`tools/audio_suite.py --task place` selects it without a separate YAML sheet.

The object is a 60 mm wooden cube with 1 mm chamfers. The receiving disc retains
the cube/plate family's 59.4 mm radius and 8 mm thickness, with a 0.5 mm edge
bevel and 96 radial segments. It has a flat top, not a concave dish. Visible and
convex collision meshes share vertices. Nominal densities are 650 kg/m3 for the
wood and 2500 kg/m3 for the disc; closed-mesh volume integrals determine mass,
centre of mass and inertia. These are modelling assumptions, not measurements
of the surfaces pictured by the renderer. `tests/tasks/test_audio_place.py`
checks dimensions, watertight topology and analytic mass bounds.

The cube uses the existing Wood001 maps (Module 03 §9). The disc has an ivory
surface with a thin blue glazed band inside its edge. The band is surface
decoration with no separate collision body. The camera includes both possible
plate sides and the pickup/withdrawal path. The existing workpiece light rig
illuminates the factory workbench. These assets belong only to this variant.

Placement retains the original height, upright, opening and speed checks.
Containment uses the flat top radius, excluding the bevel; this reduces the
original centre tolerance by 0.5 mm. It additionally requires a measured lift of
50 mm, tool-centre distance
over 100 mm from the cube, jaw loads below 0.1 N, solved cube/disc normal load
over 0.05 N, disc linear speed below 5 mm/s, both angular speeds below 0.1 rad/s,
disc upright score over 0.996, and disc bottom within 1.5 mm of the table.
All completion conditions must hold together for one second. Negative controls
in `tests/tasks/test_audio_place.py` reject a hovering cube, a still-loaded hand,
a moving disc and placement without a prior lift. Full robot trials verify
actual grasp, placement and retreat after geometry changes.

The original 16 privileged values are followed by nine named placement evidence
values: lifted flag, tool distance (m), maximum jaw load (N), disc speed (m/s),
cube angular speed (rad/s), disc upright score, pair normal load (N), disc height
error (m), and disc angular speed (rad/s). Task metadata states their slices.
The contact channel is sampled at the 30 Hz control clock. This remains rigid
contact simulation; it does not generate audio or model elastic vibration.

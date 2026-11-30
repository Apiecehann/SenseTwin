## 22. Shared presentation of the remaining audio interactions

Catalogue entries 05–32 select `factory-audio`, an explicit scenery profile
registered alongside `factory` (§14.1). Their YAML sheets own the camera.
The diagonal view follows placement (§19); the interaction stays near the
centre; filling's raised outlet, the tall screw mechanism and the knife's lift
arc use a wider frame along the same viewing direction. The four workpiece lights from tapping (§18) illuminate the
contact region. The original 01–04 profiles are independent of this profile.
The contents presentation sheet in `examples/replay_render/audio-contents.yml`
adds an elevated `contents` view for observing vessel interiors. It supplements
the shared diagonal `scene` view through the existing presentation-camera API
(Module 11 §14), replaying the same recorded states at the same frame rate.
For sloshing and shaking, `audio-vessel-contents.yml` instead binds a virtual
presentation camera above the cup interior, below the occluding gripper palm.
An attached presentation light illuminates the interior shadowed by that palm.
This view follows the vessel and shows motion relative to its walls; the main
world view continues to show the robot and vessel trajectory. It is a diagnostic
view of the recorded states, not a claimed physical camera installation.

The profile decorates the existing USD scene after Newton builds its model.
Wood001 and Metal027 maps (Module 03 §9), brass, enamel, rubber and cloth appearances
distinguish working surfaces, tools and compliant specimens. Rectangular
parts receive small visual chamfers, bounded by 0.8 mm and one fifth of their
thinnest dimension. Collision geometry, mass, joints and contact parameters
remain the original physical model. Chamfers and fixture fasteners are visual
details, not additional simulated contacts. Fixed ramp and funnel supports
show how those stationary fixtures attach to the bench. Container walls retain their
original inner dimensions; the connected visual shell and rim do not claim
a different fluid collider. The original source primitives remain in USD
with their physics attributes and become invisible to the camera.

Shaking and granular pouring use clear glass for both vessel shells, with
polished metal rims and the original amber beads. The RTX material uses
OmniGlass with solid walls; the wall thickness and open mouth remain the
original shell geometry. The factory lights and cameras are unchanged.
The profile requests twelve specular/transmission bounces through the
stage attribute described in Module 01 §11 (`deps/stage_audio.py`), so rays
can cross both sides and the base without stopping at the default depth.
These videos replay the original rigid bead poses, without a new simulation
or a change to particle count, colour, contacts or task outcomes.

Rigid decorations inherit their original body's transform. Deformable
surface coordinates are bound to the rest mesh and follow the recorded
vertices; the replay still restores every particle position and velocity
(§17.5). Liquid remains an explicit particle view (§17.7), without an invented
continuous free surface. No new acoustic model or calibrated material
properties are implied by these appearances.

Validation checks that decoration adds no physics APIs, leaves collider and
joint attributes unchanged, follows body transforms and keeps particle
topology. Trials retain task-specific acceptance; completing a controller
schedule alone cannot pass. Presentation replays use the checked geometry
hash and recorded poses, and preserve the source seed and outcome. The suite
allocates its per-episode maximum step allowance to every requested episode.

### 22.1 Offline liquid reference

`tools/refine_liquid.py` exports the first complete recorded episode's rigid
poses and scene, then runs a separate liquid calculation. `--solver flip`
uses Blender FLIP; `--solver pbf` selects the fixed-mass transfer reference
in §22.3 and requires `--surface volume-constrained`. The
vessel and paddle follow the recorded poses at 30 Hz; the liquid has its own
new state. This is a one-way fluid reference for presentation, not a replay of
the original MPM particles, a replacement sensor dataset, or a new controller
success result. The output records the source recording hash and the numerical
settings. The source recording remains unchanged.

Moving vessels use a translating, nonrotating computational frame. Its origin
follows the recorded vessel translation; effective gravity is world gravity
minus the origin's acceleration, estimated by centred differences at the
recording rate. Every boundary uses the same change of coordinates and the
renderer applies its inverse. Recorded rotations remain actual moving
boundaries; this method introduces no rotating-frame approximation. Stirring
uses the world frame so the receiving vessel stays stationary.
For moving cups, a Blender adapter supplies analytical rigid wall velocities
at the solver's staggered grid faces. The cup uses its recorded angular motion;
world-fixed boundaries use the translating origin's opposite velocity. Signed
distances select the nearest cup, floor, receiver or funnel wall. The adapter
runs before each liquid substep and fails if it cannot attach to Mantaflow.
Substeps at the same recorded pose reuse the same rigid velocity field; a
different frame or grid shape recomputes it before applying the boundary.
Its grid conversion uses Blender's 2.5 solver-time units per physical second.
Adaptive stepping uses a CFL limit of 1 and between 4 and 16 substeps per
recorded frame; the native contained-tilt regression exercises these defaults.
For transfer, the receiver contributes swept domain bounds from the first
15-degree tilt onward. During earlier upright transport only the source is wet;
if frame acceleration exceeds 3 m/s2, the full receiver path is included.
Domain borders are open so escaped liquid is measurable as volume loss, and
containment/volume checks remain required before publication.

The closed glass shell follows the rigid model's inner walls: 25 mm source
half-width, 87 mm receiver half-width, 6 mm walls and 77 mm internal height.
The initial nominal volumes are the source MPM particle masses divided by
998 kg/m3: 252 particles at 6 mm spacing for a source cup, or 1024 particles
at 9 mm spacing for stirring. FLIP grid resolution and resampling determine
the new particle count; it is not obtained by duplicating recorded particles.
The grid spacing, particle settings, collision sampling and Blender version
are written beside the output. Both the source cup and receiving basin remain
clear glass so their water is visible; matching other tasks concerns the
background and lighting, not opaque container finishes. Glass and water use
distinct refractive indices; the robot retains its recorded geometry, pose
and diagonal camera.
Rendering an existing fluid cache preserves its saved boundary geometry.
The presentation imports the factory's area lights, including their positions,
sizes and colours. Cycles uses intensity conversions of 0.044 for workpiece
lights and 0.011 for room lights, plus the Standard sRGB view, calibrated
against the factory task previews; it does not add a
second lighting rig. Imported MDL robot materials use named Cycles equivalents.
The filling outlet is drawn from the same fixed panel poses and dimensions as
its fluid boundary, with a steel finish and the existing support posts.

The optional Blender executable is declared in Module 01 §9.10. Its native
cache is separate from the source recording. Inspecting the calculated liquid
for containment during transport, transfer, surface continuity and finite
coordinates is required before publishing a reference video. Old MPM success
metadata does not certify these new fluid states.
The optional native regression in `tests/tools/test_refine_liquid_physics.py`
checks a suspended cup below its spill angle for finite geometry, wall
containment and volume drift. `OSL_TEST_BLENDER` selects the Blender executable;
without it, the ordinary Python suite skips this external solver check.

### 22.2 Volume-constrained presentation surface

`--surface volume-constrained` selects a presentation reconstruction from the
cached FLIP particles. `--stage surface` explicitly applies this reconstruction
to a completed cache. Native particle positions and velocities remain unchanged.
The native improved particle level set is rebuilt without joining the coarser
advected level set. Its isovalue is fitted to the initial nominal water volume;
the displacement is bounded to -0.4 through 1.5 mesh cells. Surface normals,
glass and lighting then use the same renderer as §22.1.

The output retains the original native mesh-volume audit, the reconstruction
offsets and independent particle containment/finite-coordinate checks. A fitted
surface volume is a rendering constraint, **not evidence of solver volume
conservation**. These clips remain presentation references and cannot replace
the original MPM trial outcomes or certify a new fluid dataset. Failed native
volume checks remain visible in the metadata rather than becoming passing
physical checks after reconstruction.

Pouring's camera eye and target move upward together by 60 mm to retain the
raised side grasp. The diagonal direction and lens remain unchanged; the
exported job records the actual presentation camera.

### 22.3 Fixed-mass particle reference for liquid transfer

The PBF reference uses 16,384 equal-mass particles for the source cup's
54.432 mL, with 32 substeps per recorded frame and four density iterations.
The method follows the density projection in
[Position Based Fluids](https://mmacklin.com/pbf_sig_preprint.pdf).
Warp hash grids include sampled solid volumes; overlapping funnel panels are
sampled as a union so their overlap does not count twice toward density.
Analytical box contacts and swept contacts follow the recorded rigid poses.
The table uses dissipative tangential contact; no calibrated fluid/material
parameters or new source-task success result are implied.

Particle count, finite coordinates, transport containment, density residuals
and the fraction received in the basin are recorded separately from meshing.
The rendering domain covers the computed particles, including small splashes.
Blender's particle level-set mesher converts these positions into the bounded
presentation surface in §22.2. A one-frame empty-scene bootstrap initializes
that mesher; its FLIP states are not used as the liquid trajectory. Grid origin
and physical spacing follow the native cache header. Fixed particle mass and
fitted display volume remain distinct from a validated incompressible solve.
`deps/liquid_reference_pbf.py` runs in the project's Warp environment;
`deps/liquid_reference_pbf_surface.py` runs in Blender for meshing. Both use
the exported job and rigid trajectory, without depending on an earlier FLIP
simulation. PBF supports pouring, filling and contained sloshing; stirring
continues to use FLIP. The native renderer consumes either mesh sequence.

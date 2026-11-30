# 04 Hardware — the contact model and the grasp

## 5. The contact model and the grasp

### 5.1 Solver and contact settings that shipped

| setting | shipped value | meaning |
|---|---|---|
| physics rate | 600 Hz, `dt` = 1/600 s | the `precise` preset |
| control rate | 30 Hz, decimation 20 | `decimation = round(physics_hz / control_hz)`, so the rate cannot drift |
| solver sub-steps | 10 | a 167 us solver step; the collision pipeline runs once per physics step |
| integrator | `implicitfast` | |
| `njmax` / `nconmax` | 1200 / 600 | sized for the hydroelastic contact set, not the point set |
| `impratio` / `cone` | 1000.0 / `elliptic` | with `iterations` 15, `ls_iterations` 100, `ccd_iterations` 35 |
| `update_data_interval` | 2 | the solver reuses the previous step's contact manifold |
| `use_mujoco_contacts` | False | Newton's GJK/MPR pipeline is the contact source |
| hydroelastic | on, pads and objects | both shapes of a pair must carry the flag |
| `condim` | 6, on the objects | a pair resolves to the maximum, so every object contact widens |
| `mu` / `mu_torsional` / `mu_rolling` | 3.0 / 0.04 m / 0.01 m | the 40 mm torsional and 10 mm rolling levers |
| `contact_ke` / `contact_kd` | 250 kN/m, 320 N.s/m objects+table | the cube-in-plate family's stiff support contact; Newton's 2500/100 elsewhere |
| shape `gap` | 0.01 m objects, 0.1 m jaws | the jaws generate contacts out to 10 cm |

- `num_substeps` divides the physics step; it refines integration alone, not the rate.
- Lowering `dt` also raises the collision rate; `update_data_interval` changes only manifold staleness.
- Sub-stepping costs +6 % per cycle at 2, +21 % at 4, +82 % at 8, against one.
- Per control step: 4.3 ms fixed, 0.37 ms per sub-step, 1.04 ms per collision rebuild.
- A hydroelastic pad-object pair writes a contact per pressure facet: the grasp adds about 55 contacts.
- One pad has measured 118 contacts; 600/400 still overflowed with a live request of 620.
- An undersized buffer is reported once, then constraints drop silently.
- The collision pipeline allocates 2850 rigid contact slots; `nconmax` cannot exceed that.
- `impratio` 1000 and `ls_iterations` 100 are Newton's own manipulation example's values.
- At one sub-step that block measured worse; at ten it is the margin, worth 1.9 deg of wedge.
- `kh` is 1.0e11 N/m^3, but the MuJoCo solver never reads `material_kh`; `kh` has no config seam.
- The *object* contact's `ke`/`kd` do have one: `tasks.cfg`'s `contact_ke`/`contact_kd` reach `shape_material_ke`/`kd`
  through `deps.newton_contact`'s `MODEL_INIT` write, which is the MJWarp path's own spring.
- `NewtonShapeCfg` declares only `margin` and `gap`: the reachable knobs are the solver's, the builder's `ke`/`kd`
  and the finger gains.
- The finger hull's SDF is 64 voxels on its longest axis, 0.94 mm at a 60 mm object.
- SDF resolution must be divisible by 8; a `CONVEX_MESH` needs a scale-baked SDF retyped to `MESH`.
- Friction resolves as the pair's maximum: objects and table 3.0, jaws 1.0.
- The finger servo is 2000 N/m, 100 N.s/m damping, 200 N effort limit, 0.05 s time constant.
- The task requires a 48 Hz gripped contact, 6 samples per period or more, a step of 210 us or less.
- `precise` gives 12.5 samples per period; `approximate` 6.25 at 11 % less cost.
- A 120 Hz / 40 sub-step arm ties on grasp but gives 2.5 samples per period: refused.
- The solver step's plateau is 170-210 us *for the grasp*; 52.1 us over 160 sub-steps is past it and worse.
- The *object* contact's plateau is finer and measured on placements: on the shipped plate **4 of 6** attempts latch at
  166.7 us against **14 of 16** at 55.6 us. The finer arm costs about 2.5x a control step and is **not shipped**
  (`runtime.cfg.PHYSICS_PRESETS` records it), so the shipped object contact runs with its manifold rebuilt 2.5 times per
  period of its 241 Hz spring.

### 5.2 Measured contact behaviour (stiffness, forces, resolution)

| interference | force | local slope |
|---|---|---|
| 0.00 mm, first contact | 2.8 N | |
| 0.91 mm | 15.5 N | the toe: the target force arrives within a millimetre |
| 1.80-2.66 mm | 13.6-15.1 N | a plateau, where position barely matters |
| 4.45 mm | 31.7 N | 13.2 kN/m |
| 8.94 mm | 90.8 N | 13.2 kN/m |
| 13.5 mm | 152 N | 9-10 kN/m |

- Over five presses, fitted in the 7.5-45 N grip window: stiffness median 3.6 kN/m.
- A 15 N grip needs about 1.3 mm; the contact onset sits at 30.9-34.9 mm of finger travel.
- One 0.05 mm press step moves the force 0.18 N; the peak over a press is 64-321 N.
- The hydroelastic pad-object pair measures 9.9 kN/m median, range 1.2-36 kN/m.
- The point pair measured 3.6-4.3 kN/m; the manifold is stiffer by about 2.5x.
- MuJoCo's own contacts have no invertible law: fits of 292, -78 and -990 N/m over 15 mm of travel.
- A one-sided jaw load is balanced by the palm, within 10 % in 18 of 20 steps, or by the table.
- Consecutive control steps read 0.0 N then 4286.8 N on one jaw: a sampled peak is not a load.
- At the physics rate the close is a 2.25/2.33 N per-jaw mean, with a 77.8 N largest substep peak.
- The lift's mean is 154.7/142.7 N with 5.8-6.4 kN substep peaks; the place reaches 24.7 kN.
- A control-rate peak jaw force is a lower bound on a peak, never a load.
- A 15 N close criterion is unreachable: jaw force is deflection times 2000 N/m, so 15 N is 7.5 mm.
- Against a 2 mm press the ceiling is 4 N; the shipped criterion is half that, 2 N, held 3 steps.
- One deterministic command gave four outcomes over four runs, one a 781 m ejection; the onset spreads 4.0-8.7 mm
  across runs and 5.3-5.6 mm with the reset noise zeroed; the peak force spreads 2-10x, 22x once; onsets repeat at
  discrete values (33.369 mm and 38.697 mm each recur five times).
- Two presses can be bit-identical and later runs read a continuum, so no two-attractor picture holds.
- A per-run spread is high variance (0.407 mm against 5.328 mm), so no single run can rank two configurations;
  `tools/diag_grip_force.py` enforces 4 repeats and reports settable and repeatable separately.
- Rate comparisons need per-cycle seeded layouts: one command read 6/12 and 0/12 on different layouts.
- A CUDA-graph capture is 3.0x faster and a different realisation (16/16 eager, 15/16 captured); hold it constant.
- The point model wrote one contact per pad in 4 of 6 runs; hydroelastic writes 4.9-17.8 mm patches.

### 5.3 The lean, the wedge and the spin

- Two flat pads constrain the distance across the closing axis and nothing else. Rotation perpendicular to that axis
  tips an edge toward a pad and widens the grasp (**the wedge**); rotation about the closing axis spins the gripped
  faces in their plane, which the jaws cannot see.
- On the cube the pads close to 59.9-62.5 mm, and the carry opens them to 67.8-81.1 mm.
- The object presents 81.6-101.7 mm: a face diagonal is 84.9 mm, a space diagonal 103.9 mm.
- Jaw travel is 80 mm; the widest span is 88 % of it on the 60 mm cube, 73 % on a 50 mm cube.
- Slack is negative in every cycle, so the pads are pressed into a diagonal, not loose around a face.
- A yaw is invisible to the tilt test: a cube yawed 45 deg presents 84.9 mm at 0 deg of tilt.
- The upright threshold 0.95 is 18.2 deg, so a carry can pass its own limit and settle on release.
- The wedge starts in the lift: the close ends with a symmetric 2 N pinch and 0.0-0.1 deg of tilt.
- One step later the load is one-sided: 0.0 N against 86.0 N at 1.3 deg, then 301.2 N at 5.6 deg.
- With the arm pinned the cube turns 0.4-3.6 deg in four seconds and the pads move at most 0.19 mm.
- A still hand holds the object; the arm drives the wedge, its palm at 568.9 N on a 2.12 N object.
- The object rides up the pads: median 4.48 mm, worst 8.12 mm, past a millimetre in 7 of 8 cycles.
- No paced arm carries clean: 5 to 7 of 8 clean lifts and 0 of 8 clean carries in every arm.
- The object is not spinning: 0.62-1.81 rad/s of tumble against 0.19-0.54 about its own axis.
- A single-step jump of 2-4 rad/s needs 14-27 mN.m; weight over a 10.05 mm lever supplies 25 mN.m.
- So a visible spin is a fall about the pads' edge: the arm must keep the mass inside the band.
- The rolling lever 0.01 m holds the object: 47/48, against 30/48 at 0.1 mm and 33/48 at 1 mm.
- The torsional lever 0.04 m resists twist: 0.25 deg median, up to 25.0 deg at the 5 mm default.
- The dimension alone changes nothing (26/48); the coefficient behind it is the lever.
- The torsional lever does not move the wedge at 20, 40 or 80 mm (paired medians within 0.05 deg).
- Doubling the press moves the turn by 1 deg and the ride-up by 0.3 mm.

### 5.4 Grasp height, clearances and the object's shape

- Top-down the pads span 63.6 mm vertically; side-on, 11 mm below to 10 mm above the tool height.
- The tallest object whose mass can sit at the face's midpoint is 2 x (44.95 - 7.57) = 74.76 mm.
- The 60 mm cube straddles that with 7.4 mm to spare; a 90 mm cylinder is 15.2 mm past the bound.
- The window is a fixed 36.17-53.73 mm below the tool point, so a grasp height is only where it lands.
- The cube's 23.73 mm clearance puts the window's lower edge on its mass, palm gap 16.16 mm.
- At the **material's own gel** crossing the mass is what the slide pays for: 10.63 mm at 48 mm against 6.36-6.45 mm at
  53.73 mm.
- That sweep is the coat's and not the geometry's: the same 60 steps run 19.73 / 15.68 / 10.63 / 6.72 / 6.38 / 6.79 /
  6.07 mm over 40.5-60.1 mm of tool height, falling monotonically and saturating at 6.1-6.8 mm.
- At the gel a carrying sheet states, the same seven heights read 1.03 / 0.89 / 0.69 / 1.18 / 0.71 / 0.62 / 0.68 mm of
  slide and turn at most 1.43 deg: a run's own sampling and no trend, because a crossing is only expensive while the coat
  cannot follow its frame (`docs/04-hardware` §14.2).
- The rotation follows the same rule: 5.31 deg free / 1.40 blocked at 48 mm against 4.51 / 0.10 at 53.73 at the material's
  own, and at the grasp gel at most 1.43 deg whole over the seven heights — 1.06-1.08 of it at the shipped one, 0.06 across
  the closing axis — so the spin about the free axis is the viscosity's and not the height's.
- The cup's 10 mm clearance is a tool height: the palm clears an object 10 mm below it by 2.43 mm.
- Grasp heights are relative to the origin, and the origins differ: the cup's is at its base. The height is resolved
  per spawn mode, which is what keeps the cup off the table at reset.
- A top-down grasp of the cup is impossible: the palm needs 106 mm, the pads must clear the lip at 79 mm.
- Measured top-down on the cup: 0 of 16 at every height, palm contact in 11 of 12 cycles at 0.0700 m.
- The cup's load-bearing band is an 11 mm lip, so a slip past it loses the cup.
- The cup's wall caps the press: 3.80 mm at the rim, 2.283 mm at the 45 mm side height, 1.86 mm low.
- At the 45 mm side grasp: outer radius 27.97 mm, press 0.783 mm, commanded width 27.188 mm.
- The measured centring error there is 2.5 mm, which puts the loaded pad 1.0 mm through the wall.
- The shipped width is the contact radius minus min(0.004 m, wall - 0.0015 m).
- A solid object's press is 2 mm: past the 1.3 mm a 15 N grip needs, short of the 376 N at 4 mm.
- An 80 mm opening around a 60 mm object leaves 10 mm per side against a roughly 5 mm waypoint error.
- A side grasp closes at the centre of mass, raised only to keep the palm off the table.
- On a centred cylinder the 45 mm constant puts the pads on the rim: 0 of 8, 254.34 mm of slip.
- Its own centre reads 8 of 8 with 3.87 mm, so the height is the whole difference.
- The placement score separates neither the heights nor the objects: 16 of 16 at the shipped 53.73 mm on the paired
  16-layout design, and 16 of 16 for the cylinder at *its* own height.
- The **2/16** the cube's field used to quote for the cylinder is not reproducible on the shipped code: the same design
  reads 16 of 16 for the cylinder at the 55 mm that number was measured at as well as at the top bite.
- The cylinder's **palm load** is the other thing a placement score cannot see: on the eight pinned layouts
  `tools/diag_grasp.py --repeat 8 --noise 0.030 --seed 7` samples with `--cup-spawn-mode proxy`, the 48 mm arm loads it
  in **8 of 8** cycles at **103.2-307.8 N** where the **81.17 mm** the task derives reads **0 of 8** and **0.0 N** and
  the **55 mm** the config used to ship reads **3 of 8** — and all three place the object in **8 of 8**.
- Free to place and free to grip are different questions, and a placement score cannot see the second.

### 5.5 Traps

- A jaw reading is the net force on that jaw; check the partner before calling it a grip.
- A contact reading is one physics substep written once per control step: a 5 % sample.
- A criterion above the geometry's ceiling cannot fire: jaw force is 2000 N/m times the deflection.
- `SimulationCfg.physics_material` is ignored on the Newton path and `ShapeConfig.mu` defaults to 1.0.
- Read friction off the built model; a pair resolves to the maximum of the two shapes.
- A rolling or torsional coefficient is inert below `condim` 4 and 6: the model carries it, physics does not.
- A flag on a `CONVEX_MESH` with no baked SDF, or on a type the pipeline cannot route, is no contact at all.
- Read the flag back off the built model; an SDF-less shape reads downstream as "the pads never touched".
- `nefc overflow` is reported once, then constraints drop silently; `nconmax` cannot exceed 2850.
- Body labels match case-insensitively and not by prim path, so an exact-case match selects nothing.
- A pad pressed past the wall passes through and pushes the inner surface outward, which is no grip.
- The press must exceed the 1.5-2 mm centring error, while a 2.283 mm cup wall caps it at 0.783 mm: a thin-walled cup
  cannot satisfy both, so its press is the wall-bound value, not 4 mm.
- The eleven mass-properties warnings per build are false positives: density 1000, mass 0, zero inertia, one collision
  mesh per link, built masses equal to density times volume to six figures. Do not author a mass or drop a collider to
  silence them; either guesses at computed dynamics.
- The proxy cylinder mesh was wound inward: 0 of 96 faces faced out, 48 of 48 drawn were interior.
- Spawn heights follow the origin convention: a centred primitive sits half its height up.

### 5.6 Policy-visible three-axis contact resultant

Policy force observations are described in [contact-force.md](contact-force.md) (§5.6).

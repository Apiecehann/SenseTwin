# Acoustic Engine Regression Baseline

The engine's audible output is pinned as reference PCM, not as a hash. A hash of the rendered buffer changes when numpy or BLAS changes floating-point association order, which made the previous SHA-256 canaries fail on unchanged physics. The baseline is therefore a small set of rendered buffers compared with an absolute tolerance, plus a same-process determinism check.

## What is pinned

| Item | Location | Content |
|---|---|---|
| Golden buffers | `tests/sensors/pbr_engine/data/golden_v4.npz` | Ten one-assumption canary renders as float32 PCM plus a JSON metadata block. `golden_v3.npz` stays as the residual reference. `golden_v4.npz` becomes the movement reference once stage 2 re-records `golden_v5.npz`. |
| Comparator | `tests/sensors/pbr_engine/golden.py` | `GOLDEN_VERSION`, `ATOL = RTOL = 1e-6`, `render_canaries`, `compare`, `assert_matches`. |
| Canary definitions | `tests/sensors/pbr_engine/fixtures.py` | `canary_observations()` and `golden_observations()` build the observations the buffers come from. |
| Dependency pins | `sensetwin/sensors/audio/pbr_engine/constraints.txt` | Exact `numpy`, `scipy` and `soundfile` versions used to record the baseline. |

Tolerance policy: the comparator checks `max |actual - want| <= atol + rtol * max |want|` for each buffer. A change beyond that tolerance is a physics change, not floating-point noise, so it must be explained before the baseline is re-recorded.

The golden metadata records `numpy`, `scipy` and `golden_version`, so a mismatch reports which environment produced the file. `tests/sensors/pbr_engine/test_dependency_pins.py` checks that the declared pins, the golden metadata and the tolerance constants agree; it does not compare the running interpreter's `numpy`/`scipy` versions, because a patch release may still render within tolerance. `golden_v2` was recorded under `numpy 2.5.5`, so the pin moved to that patch release. The previous baseline was recorded under `2.5.3` and rendered bit-identically under both, so the pin tracks the recorder rather than a compatibility floor.

`golden_v3` is the baseline of the completed complex-radiation migration. Its first recording was made before any of that migration's remaining physics changed, and it is bit-identical to `golden_v2` under the same pins: the ten buffers were compared by the SHA-256 of their float32 bytes and every one matched. The version bump therefore records the recorder, not a physics change; the later commits of the migration re-record it, and each move is explained where it happens below.

The migration's first re-record is `slide_hit`. A body that rests on the bench carries the bench's modes in its own bank, so when both colliding bodies are seated the surface is driven twice. Its two pressures are now summed as one phasor and rendered once (see [complex radiation](physics/radiation.md)); the previous code split their hypotenuse between the banks. The canary moves by `1.76e-2` on a `7.6e-2` peak, which is the bench's share added coherently instead of in power. The other canaries either have one seated body or no bench at all, so they are unchanged. The same re-record widened the sphere-collision ratio guard in `test_physical_plan_gates.py` from `7.8` to `8.4` dB: the impact now carries the coherent bench sum, and the band still guards the dipole cancellation.

## Single-assumption migration

The canary paths now radiate through the one aperture. `golden_v4.npz` is the current baseline: every canary is pinned to its one-assumption render, and `golden_v3.npz` stays in the tree as the residual and movement reference.

The conversion does not move: `GLOBAL_MIC_GAIN` stays at `0.186` digital full scale per pascal. The operator changed instead. The aperture kernel is the free-field \(4\pi\) one, so every face pressure is half the baffled \(2\pi\) value and \(R_{\mathrm{rad}}=4\pi\lvert g\rvert^2/Z_0\) is the power of the same \(g\). The loudest canary (`wood_strong`) peaks at 0.87 and the strongest box dipole at 0.98 of full scale; there is no limiter, and a path the operator does not touch stays within 0.02 dB of `golden_v3`.

The canaries each stage moved are in the table below. The stage-movement ledger that recorded them (`golden_ledger.MOVED_BY`) was retired once `golden_v4` became the baseline; the table stays as the history of how v4 was reached, and `golden_v3.npz` keeps the residual comparison.

| Canary | Stage | Peak dB | RMS dB | Centroid Hz | Note |
|---|---|---|---|---|---|
| `cup` | S1 | -1.7 | -4.4 | 2910 | exact 4 pi wall aperture + true rim/floor lobe pickups |
| `box_center` | S1/S2 | -6.0 | -5.2 | 652 | lid and frame on the 4 pi aperture |
| `box_edge` | S1/S2 | -3.6 | -3.7 | 651 | lid and frame on the 4 pi aperture |
| `wood_light` | S1 | -1.8 | -1.3 | 2094 | block bulk families get physical faces; the table object's frame carries the low band |
| `wood_strong` | S1 | +1.7 | +1.5 | 3010 | block bulk families get physical faces; the table object's frame carries the low band |
| `nest` | S1 | -4.6 | -4.5 | 4374 | nested shells through the one aperture, resting on the table object |
| `slide_hit` | S1 | -1.6 | -0.5 | 934 | the sliding block's own bank is coherent, resting on the table object |
| `mat` | S1/S2 | -5.3 | -5.4 | 206 | pad compression piston over the loaded footprint |

The table object moved the two struck-block canaries into the low band. The body resting on the table now carries the table's frame as well as its top: the canary bench heaves at 562 Hz and rocks at 863 and 884 Hz on four 27 mm aluminium posts, and the blocked 400–1400 Hz share rises from 0.10 to 0.38 (`wood_light`) and from 0.04 to 0.13 (`wood_strong`) while the share above 2 kHz stays above 0.53 and 0.81. Two bands were re-centred on that measurement rather than on the legless bench: the struck-block listening band's lower edge moved from 600 to 400 Hz, because the frame's own heave is the thud and the old edge excluded it, and the sphere-collision strike-over-coast ratio widened from 2.6 to 4.5 dB because the frame adds a coherent low transient to the strike. `wood_light` and `nest` left the exception list, since their centroid ratios returned inside the reality envelope.

`golden_v4` is recorded from the unified surface paths. Fluid shear/bubble, pore jets, granular beds and fracture cascades are registered phase-free statistical sources in `physics/assumption_audit.py`; they are not part of the ten canaries, and the audit has no pending second assumption.

## Assembly graph and scene path

The constrained-node-graph compiler is validated by analytic equivalence and property tests in `tests/sensors/pbr_engine/test_graph_*.py`, not by a new golden set. The sealed lid is compared with `_sealed_lid_modes`, the double panel with its two-degree-of-freedom formula, the guitar preset's lowest mode with the Helmholtz A0 limit, and the modal bank must satisfy port reciprocity and the radiation/damping bound. The ten canaries are still the audible baseline, but they no longer exercise only the legacy `shape` path: a family that has moved renders through its scene.

## Scene debt against golden_v4

A family's move is a change of source, not of sound, so it is not allowed to re-baseline the canaries. Two records enforce that:

| Record | Location | What it holds |
|---|---|---|
| Bank fingerprint | `tests/sensors/pbr_engine/scene_records.py` | Per shape, the mode count, label counts, first and last frequency, first modal mass, longest RT60, pickup and gain maxima, as measured before the move and as decided after it. A move that changes a fingerprint must name its physical reason and the stage that settles it, by repaying it or by carrying it into that stage's baseline. |
| Canary debt | `tests/sensors/pbr_engine/golden_ledger.py` | Per canary that moved while a family is knowingly incomplete, the measured peak, RMS and centroid movement, the physical reason and the remedy. An entry is debt against `golden_v4`, never a new standard. |

The debt is against `golden_v4` only. `--update` is not used while a family is knowingly incomplete, so `--check-known` accepts exactly the ledger plus the stage's movement table. A canary in the ledger reports as an expected failure in `test_golden_regression.py` instead of passing quietly, and `test_golden_debt.py` fails if the tables and the actual movement disagree in either direction — an unlisted move or a stale entry. A later stage repays an entry by bringing the binding back or carries it into that stage's baseline; the box's two entries could not be repaid and are in the movement table, so the ledger is empty.

## Stage 2: a movement table first, then one re-record

Stage 2 changes the physics on purpose: a sustained contact sets the group's modes, so a canary that holds a body on the bench has to move, and a per-commit re-record would erase which change moved it. The stage therefore keeps the no-re-record rule per commit and relaxes it per stage.

- Every move is recorded in the stage-2 movement table with the work package that caused it, the old and new peak, RMS and centroid, and the reason. The checks accept `golden_ledger.DEBT` plus that table and nothing else.
- A canary with a recorded move reports as an expected movement rather than a pass, exactly as a ledger entry does today, so an unrecorded move still fails.
- At the stage's end one re-record writes `golden_v5.npz` and `GOLDEN_VERSION` becomes `5`; the ledger empties, the movement table becomes the history of how v5 was reached, and `--check` passes against the new baseline.
- `golden_v4.npz` stays in the tree as the reference every movement was measured against. It is not deleted when v5 becomes the baseline.

The movements the stage expects, each recorded when its own work package lands:

| Source | Canaries | Why the sound moves |
|---|---|---|
| A held body's modes | whichever canary holds a member on the bench | the contact carries the body's weight, so the bench's stiffness is that of the loaded contact rather than of an unloaded one |
| The box's six-panel bank | `box_center`, `box_edge` | six panels share one cavity instead of one struck panel with a sealed-lid pair, and the legacy frame rows were a force partition at the tap that the plate element cannot restate as a joint |
| The vessel's table contact | `cup`, `nest` | the floor edge moves instead of being pinned, so the ring family returns |
| The rail's three objects | `guide` | the slab, baseplate and bench are one assembly rather than a free plate on two line supports |

The first of those movements is recorded in `tests/sensors/pbr_engine/stage2_movement.py`, which is also what `--check-known` reads beside `golden_ledger.DEBT`:

| Canary | Peak dB | RMS dB | Centroid Hz | Reason |
|---|---|---|---|---|
| `box_center` | +6.2 | +5.1 | 562 | six panels share one cavity: all six radiate, the enclosed air is no longer a source of its own, and the contact reads its series compliance from the panels instead of a one-lid Ritz pair |
| `box_edge` | −12.8 | −12.7 | 605 | the legacy frame rows were a force partition at the tap; a rim joint cannot be stated because the plate basis makes the rim a node |
| `wood_light` | −2.4 | −4.0 | 1422 | the receiver and the bench are one contact group: the strike's work reaches the table through the contact junction, the bench radiates as a member, and the striker's reaction drives its own group with the opposite sign |
| `wood_strong` | −4.6 | −5.8 | 1834 | the same binding; the block's high band gives level to the bench's low band |
| `mat` | +0.04 | +0.08 | 207 | the pad's scene drive differs from the body calibration by 0.2%, and its bench is a coupled member rather than rows |
| `guide` | +5.6 | +10.8 | 956 | the slab, its steel baseplate and the bench are three members of one group rather than a condensed Ritz pair; the group's line contacts carry the fixture's load, and the plate basis's nodal rim puts the slab's bending band where the simply supported family puts it |

`guide` is the rail family's canary. It was not one of `golden_v4`'s ten buffers, so its old render is the legacy resonator's measured values (peak 0.0780, RMS 0.00351, 723 Hz centroid) and the new render is pinned by the movement table and a dedicated regression test; `--check-known` still compares the ten stored buffers and the movement table still names every one of them. The rail tap's envelope and attack bands in `test_metadata_projection.py` were re-centred on that movement for the same reason: the three members now carry the tap, the slab's first assembled bending mode is the attack band, and the tail is the group's own decay.

The box moved from `golden_v4`'s peak 0.0373, RMS 0.00175 and 652 Hz centroid (`box_center`) and 0.0657, 0.00288 and 651 Hz (`box_edge`) to the values in the table. `box_center` is louder and lower because every panel radiates and the enclosed air moves with them instead of acting as a source of its own. `box_edge` is quieter because the legacy family split the strike force between the struck panel and two frame rows (`1 - centre`), and the scene has no frame member to take that share: the plate element compiles both edge conditions on bases that vanish on the rim, so a rim port is a node of every mode and a `contact`, `support` or `glue` junction there carries no work. `test_box_frame_limit.py` pins both facts, and a rail tied to the rim compiles silent. Neither canary is within `golden_v4`'s tolerance, and no scene calibration can put it there: the frame needs a plate basis with an edge or rotation coordinate.

The six expected failures of the stage-1 baseline are settled here: block rocking, bowl foot and wall foot are now stated by their own scenes (a resting block's four foot supports, a resting cap's foot, a stated table's foot transmission into the wall), the vessel ring stays an expected failure until its table contact lets the floor edge move, and the two golden debts are carried into the stage's baseline as explained movements. None of them may be deleted to make the suite green.

`golden_ledger.REALITY` keeps its 16 dB reach, which the box's unbound rim set as the widest move a scene could state and still describe the same object. It bounds any future debt entry; with the ledger empty nothing reads it today.

A deviation is only allowed for a missing binding between objects: a box's panels to its frame, or an object the scene cannot compose with another. A family whose scene simply lacks one of its own inputs does not move; the open vessel is the remaining case, and `test_scene_migration.py` states that boundary. The box is the limit case: even the binding between its own panels and its frame is outside the element vocabulary, because a plate's rim is not a coordinate.

The first two migrated scenes are `flat_plate_scene` and `flat_table_scene`. Their tests keep the mass-normalized graph bank's frequencies and port normalization equal to the legacy bank, but the gain, RT60 and rendered-pressure comparisons against the legacy real bank are retired: a plate element now carries a coherent Rayleigh gain (see [complex radiation](physics/radiation.md)), which is a different radiation model from the legacy `sqrt(Z0 R/4π)` amplitude. The new gain is checked against the aperture itself, opposite-sign cancellation, the even-mode low-frequency limit and the complex readout. Both scene families cover steel and wood and all four legacy support boundaries. A scene profile no longer normalizes pressure at all: it sets boundary loss and port coupling, `test_graph_plate_scene.py` pins the bank's loss factor to that structural part plus the aperture's radiated share, and the legacy `pressure_norm` branch is gone.

The table object is `table_scene`, tested by `test_graph_table_object.py` and used by the bench family through `test_bench_modes.py`: its three rigid-body coordinates appear only with legs, each mode keeps the face of the motion it carries, the tilt faces radiate off their normal, and a bench with no audio-band mode contributes no rows. The rows a resting body receives are the object's assembled modes, so the test compares them against the table's own bank rather than against the removed plate family.

The legacy `shape` path has since moved its rectangular panel bodies onto the same aperture, which is why the baseline moved to `golden_v2`. The change is deliberate and confined to panel radiation:

- a `flat_plate`, `flat_table`, `isotropic_plate` or `orthotropic_plate` body now carries the retarded Rayleigh integral per mode instead of the area-efficiency sum \(\sigma(ka)\) over an effective radiating area;
- the per-mode gain no longer includes the excitation partition weights, so a panel's radiation no longer depends on how many of its modes a strike excites;
- the global pressure normalization was removed, so a panel is no longer scaled down by the summed radiated share; passivity now follows per mode because radiation only adds to the loss factor;
- an antisymmetric panel mode now carries exactly zero gain on the panel axis, so it is absent from the rendered pressure instead of contributing a lobe-sized estimate.

Three canaries changed (`slide_hit`, `slide_miss`, `tape`), all through the bench body those plans compile. The other canaries either have no panel body or do not render one. The migration also moved the peak pressure of panel-driven contacts, so four property bands in `test_physical_plan_gates.py` and `test_contact_audit.py` were re-centred on the new physics rather than on the old normalization. The peak of the pawl click moved from `0.36` to `0.63`, still inside its `0.30`–`0.65` band.

The support and contact junctions are tested by property and limit cases in `test_graph_table_scene.py`: a stiff support converges to a `ground` constraint, a contact with explicit values is identical to a spring with those values, and a contact profile becomes stiffer with static load. Those tests check the junction algebra without adding a golden buffer.

The closed-box scene in `test_graph_box_scene.py` is the box's template and the family's bank: it checks six-panel topology, cavity/spectrum coupling, the fluid inertance against a two-panel formula, the cavity splitting the opposed panel pair, passivity, finite rendered pressure, edge-loss decay, and that its physical area ports and radiation are not rescaled by the legacy single-plate pressure calibration. The panels state where they sit, so their retarded phases differ across the box instead of cancelling as coincident faces. `test_body_scene.py` pins the family's rule to this template and `test_scene_migration.py` to its bank. The family moved whole: the six panels are the mode set, the body has no rows of its own, and the frame cannot join it, which is why both box canaries are movements above. `test_box_frame_limit.py` states the limit: the rim is a node of every plate mode, so a rail tied to it compiles silent.

The open-vessel prototype in `test_graph_vessel_scene.py` checks wall/floor/air topology, the circular floor mode against the simply supported circular-plate eigenvalue, the air-glue constraint removing one cavity coordinate, the open air-column frequency, the wall-junction quarter wave, passivity, finite rendered pressure and port reciprocity. It is a graph-native object with mode parity, not a legacy `open_cyl_vessel` rendered-pressure gate. Its wall and the `cap` of `test_graph_bowl_scene.py` radiate through curved-surface apertures, so their decay is shorter than the area-efficiency estimate their legacy shapes still use on the shape path. The air column radiates from its mouth as a piston at the quarter-wave velocity maximum, which shortens the default vessel's first mode from 0.77 s to 0.53 s of RT60 because the open end now carries the cavity's loss. The floor's rim port is identically zero in the simply supported basis, so the `floor_wall` glue pins the wall's bottom ring and the vessel's ring family is lost; `test_the_floor_joint_does_not_pin_the_wall_ring` records that as an expected failure until the stage-2 table contact lets the floor edge move. It is the same rim-node limit that keeps the box's frame out of its assembly ([closed box](physics/scene_definitions.md#closed-box)), so the vessel's table contact needs the same moving-edge coordinate.

The rail scenes in `test_graph_rail_scene.py` check the slab's two interior line ports, the baseplate's stiff top lines and compliant foot lines, the bench's rail lines, and the three-object group: its `line_contact` junctions, its four line pre-loads, a bank whose first assembled mode is above the unbound members', passivity and finite rendered pressure. The group's bank is the family's bank; the slab scene alone is the free plate the body stage keeps when no fixture is measured. The family's line contact and its pre-load are also pinned by the group tests above.

The backed-rubber and loaded-porous scenes are full parity gates: `test_graph_backed_rubber_scene.py` and `test_graph_loaded_porous_scene.py` compare the mass-normalized bank (frequencies, RT60, scaled gains and pickups, loss factors) and the rendered modal pressure against the legacy branches.

## Running the checks

```bash
# Whole engine suite, including the architecture invariants
pytest -q tests/sensors/pbr_engine/

# Architecture only: dependency matrix, cycles, import breadth, file sizes
pytest -q tests/sensors/pbr_engine/test_architecture.py

# Baseline: bit-for-bit against golden_v4, and the debt ledger
python scripts/acoustic_golden.py --check
python scripts/acoustic_golden.py --check-known

# Scene fingerprints and the debt ledger
pytest -q tests/sensors/pbr_engine/test_scene_migration.py
pytest -q tests/sensors/pbr_engine/test_golden_debt.py

# The one-assumption guard
pytest -q tests/sensors/pbr_engine/test_single_assumption.py

# Per-canary movement against the baseline, before deciding a re-record
python scripts/acoustic_shift.py

# Re-record after an intentional physics change outside the migration
python scripts/acoustic_golden.py --update
```

`--check` is expected to be red only while `golden_ledger.DEBT` is non-empty or the stage-2 movement table has entries; with both empty it must pass, and acceptance uses `--check-known` in either case. `--update` re-records the baseline and is not part of a per-commit migration: a scene move that needs a new baseline is a move that changed the sound. It is allowed once per stage, at the stage's end, as [the stage-2 policy](#stage-2-a-movement-table-first-then-one-re-record) states.

`test_architecture.py` reads the module-level import graph and fails on a forbidden domain edge, an import cycle, a wildcard import, an eager domain package initializer, a root-facade import inside a domain, an import-breadth overrun, or an engine file at 300 lines. `material/preset/catalog.py` is exempt from the size limit: it is one authored data table, and a line-count split would invent a boundary the data does not have.

Three fluid comparisons in `tests/sensors/pbr_engine/test_fluid_acoustics.py` and the native-fluid ordering check in `test_render_stability.py` skip when the externally distributed SDT binary is absent. They are the only skipped tests in the engine suite when a native library has been built.

## Native parity

`tests/sensors/pbr_engine/test_native_parity.py` compares the built SDT-free kernel against `tests/sensors/pbr_engine/reference_kernel.py`, an independent scipy decimation and damped-pole implementation of the same C ABI. It skips when no library is built; the SDT bridge gate below builds a library that contains the kernel, so a full engine run verifies parity even without a standalone kernel build. Build one explicitly with

```bash
python scripts/build_native.py
```

and point `PBR_NATIVE_LIB` at a specific library to test another build. Parity is checked at `rtol=1e-9` against the reference, plus determinism across two calls and rejection of malformed event rows (`-2` for an out-of-range time, `-3` for a non-positive approach speed).

## SDT bridge gate

`tests/sensors/pbr_engine/test_native_bridge_gate.py` builds the optional bridge against the stub SDK in `tests/sensors/pbr_engine/sdt_stub/`, checks that the built library exports every symbol Python binds, and constructs `PBRPhysicalRenderer` from it so the renderer opens one handle. It then renders the ten golden canaries through that renderer, so the path the release uses is compared against the baseline and not only the Python oracle. The bridge compiles only when `PBR_BUILD_SDT_BRIDGE=ON`, so without this gate it has neither a build nor a test. The stub declares the API the bridge calls and nothing more: the gate covers the bridge's own code and its agreement with Python, not compatibility with a particular SDT revision.

## Relationship to the release audit

The 91-scene release gate is an external audit: it needs `SENSETWIN_SONIC_BENCH_ROOT` and the release manifests, which are not part of this checkout. `scripts/audit_acoustic_geometry.py` is the geometry part of that gate; it refuses to run without the release root (exit `2`) instead of silently passing.

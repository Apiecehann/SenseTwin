# Acoustic coverage

## Task inventory

The [general and Sonic registry](../../../../sensetwin/envs/registry.py) supplies 18 general and 26 Sonic tasks. The [Sim-26 registry](../../../../sensetwin/envs/sim2real_bench/sim26_registry.py) adds 26. The [historical collection](../../../../sensetwin/envs/sim2real_bench/__init__.py) contains 27 entries. Sim-26 takes precedence for `3d_02_hang_mug` and `aud_01_blind_pouring`, leaving 25 compatibility lookups. Counting the union would overstate the target by 25.

Run `python -m scripts.audit_acoustic_tasks report.json` to compare default contact inputs with explicit startup evidence. The report joins generic capability checks and documented Bench setup results by task. CPU fixture paths identify synthetic tests. Each task still requires independent physical validation. The episode field describes what the audit itself runs.

Each row names the first physical evidence to inspect, inferred from task intent. Every formal task also needs material, contact, robot or actuator where present, propagation and receiver checks. A row records scope only. With current default assets and sensors, only Sonic Collide passes the [generic collection startup gate](../../../../scripts/collect_args.py) for explicit PBR. This gate evaluates capabilities, so additional measured configurations can qualify. Sim-26 uses its own runner. No row has complete end-to-end physical acceptance recorded here.

| Suite | Primary check | Registered IDs |
|---|---|---|
| General | Contact | `SenseTwin-PegInsert-v0`, `SenseTwin-CubePlate-v0`, `SenseTwin-CubePlate-Play-v0`, `SenseTwin-MoveCup-v0`, `SenseTwin-MoveCup-Play-v0`, `SenseTwin-MoveCup-Tactile-v0`, `SenseTwin-HangMug-v0`, `SenseTwin-ObstaclePickPlace-v0`, `SenseTwin-PushBlock-v0`, `SenseTwin-EggCarton-v0` |
| General | Assembly | `SenseTwin-DrawerCycle-v0`, `SenseTwin-HingeDoor-v0`, `SenseTwin-SpringButton-v0`, `SenseTwin-ThreadCycle-v0`, `SenseTwin-Bulb-v0`, `SenseTwin-IkeaTable-v0` |
| General | Deformation | `SenseTwin-ClothFold-v0`, `SenseTwin-SliceFruit-v0` |
| Sonic | Contact | `SenseTwin-Sonic-Tap-v0`, `SenseTwin-Sonic-Place-v0`, `SenseTwin-Sonic-Slide-v0`, `SenseTwin-Sonic-Scrape-v0`, `SenseTwin-Sonic-Collide-v0`, `SenseTwin-Sonic-Roll-v0`, `SenseTwin-Sonic-RollRamp-v0`, `SenseTwin-Sonic-Bounce-v0`, `SenseTwin-Sonic-Spin-v0` |
| Sonic | Assembly | `SenseTwin-Sonic-Latch-v0` |
| Sonic | Deformation | `SenseTwin-Sonic-Wipe-v0`, `SenseTwin-Sonic-SheetRub-v0`, `SenseTwin-Sonic-SheetFold-v0`, `SenseTwin-Sonic-SheetCrumple-v0`, `SenseTwin-Sonic-SheetDrag-v0`, `SenseTwin-Sonic-SoftCompress-v0`, `SenseTwin-Sonic-SoftStretch-v0`, `SenseTwin-Sonic-SoftTwist-v0`, `SenseTwin-Sonic-Peel-v0`, `SenseTwin-Sonic-Tear-v0` |
| Sonic | Fluid | `SenseTwin-Sonic-Pour-v0`, `SenseTwin-Sonic-Fill-v0`, `SenseTwin-Sonic-Stir-v0`, `SenseTwin-Sonic-Slosh-v0` |
| Sonic | Particles | `SenseTwin-Sonic-Shake-v0`, `SenseTwin-Sonic-GranularPour-v0` |
| Sim | Contact | `3d_01_stack_blocks_three`, `3d_02_hang_mug`, `3d_03_roofed_bookshelf`, `3d_05_tulip_vase`, `3d_08_bimanual_hang_frame`, `tac_01_fragile_chip`, `tac_05_card_swipe`, `aud_04_spatula_scrape`, `omni_02_board_slot_insertion` |
| Sim | Assembly | `3d_04_cabinet_door_place`, `3d_06_bimanual_pen_capping`, `3d_07_bimanual_fold_glasses`, `tac_02_automotive_connector`, `tac_04_lightbulb_screw`, `tac_06_bimanual_zipper`, `tac_07_bimanual_damped_box`, `tac_08_bimanual_bottle_cap`, `omni_01_power_drill_screw`, `omni_03_snap_lock_lunchbox`, `omni_04_bimanual_stapler`, `omni_05_bimanual_slot_battery` |
| Sim | Deformation | `tac_03_tilt_whiteboard_wipe` |
| Sim | Fluid | `aud_01_blind_pouring` |
| Sim | Particles | `aud_02_pill_counting` |
| Sim | Particles | `aud_03_shake_classify_canister` |
| Sim | Instrument | `aud_05_bimanual_ukulele_tuning` |
| Legacy | Lookup | `3d_01_buzz_wire`, `3d_03_tulip_vase`, `3d_04_transparent_cup_carrier`, `3d_05_elevated_stack_blocks`, `3d_06_book_bookshelf`, `3d_07_bimanual_wrench_handover` |
| Legacy | Lookup | `tac_01_bimanual_cable_sliding`, `tac_02_hdmi_insertion`, `tac_03_paper_cup_lift`, `tac_04_bimanual_cucumber_peel`, `tac_05_pencil_sharpener`, `tac_06_credit_card_pos`, `tac_07_bimanual_bottle_cap` |
| Legacy | Lookup | `aud_02_weight_matched_shake`, `aud_03_active_tap_crack`, `aud_04_ratchet_click_dial`, `aud_05_velcro_scrape`, `aud_06_bimanual_zipper`, `aud_07_bimanual_snap_latch` |
| Legacy | Lookup | `omni_01_scarlett_xlr`, `omni_02_bimanual_clear_pour`, `omni_03_elevated_console_dock`, `omni_04_bimanual_air_shake_sort`, `omni_05_power_drill_screw`, `omni_06_fragile_chip` |

The [inventory test](../../../../tests/sensors/audio/test_acoustic_inventory.py) checks each suite against the live registry, including duplicates and historical overlap. The [regression layers](regression.md#verification-layers) track narrower tests. In particular, Collide render checks and A04 offline contact or encoding checks leave current-step online observation, same-precision replay and signed substep energy balance to verify separately.

## Generic collection startup

The [startup test](../../../../tests/sensors/audio/test_generic_pbr_startup.py) exercises the collector with one world, seed 42, one requested episode, the Panda hand and explicit PBR. Run `python -m pytest -q -s tests/sensors/audio/test_generic_pbr_startup.py` to see the collector diagnostic for each registered ID. The test stops before simulation.

```mermaid
flowchart LR
    A[44 generic task IDs] --> B[Collector configuration]
    B --> C[43 rejected before simulation]
    B --> D[Collide ready for construction]
    D --> E[Separate live trial]
    E --> F[Rejected at substep 66]
```

All 43 rejected configurations lack observed PBR microphones with poses. The additional requirements below come from the rigid collector. Passing these checks alone would leave task-specific physical evidence unverified. Names omit the common `SenseTwin-` prefix and `-v0` suffix.

| Additional missing input | General tasks | Sonic tasks after `Sonic-` |
|---|---|---|
| Rigid member bindings | All except HangMug | - |
| Declared materials for both procedural cuboids | - | Slide, Spin |
| Cuboid materials and acoustic bindings for static ridges | - | Scrape |
| Sphere material and scene bindings | - | Bounce, Roll, RollRamp |
| Glazed disc geometry, material and load binding | - | Place |
| Rigid specimen USD binding | — | Stir |
| Local traction and slip history | — | Latch, Peel, SheetCrumple, SheetDrag, SheetFold, SheetRub, SoftCompress, SoftStretch, SoftTwist, Tear, Wipe |
| Striker and fixture rail models | — | Tap |
| No further declaration gap reported | HangMug | Fill, GranularPour, Pour, Shake, Slosh |

For the six tasks in the last row, the test separately checks both USD assets against the Collide geometry contract. HangMug uses a mug and hook. The other five use cup and basin wrappers. Both assets in each pair lack the collision surface expected by that contract. Adding microphones alone would therefore admit no additional task.

The [cuboid tests](../../../../tests/sensors/audio/test_rigid_cuboids.py) use Slide geometry with synthetic hardwood and aluminum stocks, compatible masses and a kinematic support. The collector resolves the stereo rig. Synthetic recorder labels and robot geometry exercise the observer and all six independent groups compile on the CPU. This leaves the unmodified Slide task unqualified. Mass and friction alone cannot establish an elastic response or damping.

The [vector traction validator](../../../../sensetwin/sensors/audio/pbr_engine/physics/graph/validate_vector.py) supports [homogeneous sphere point traction](physics/assembly_graph.md#sphere-point-traction). Bounce, Roll and RollRamp still need verified stock, inertia, contact geometry and measured loads. Cylindrical rods remain separate. RollRamp also needs the kinematic ramp binding. The [free-edge circular thin plate](../../../../sensetwin/sensors/audio/pbr_engine/physics/modal/free_disk.py) supports vector point and whole-face traction. Place still needs verified disc geometry, material properties and scene loads bound to that model.

Collide retains its diagnostic [steel and hardwood presets](../../../../sensetwin/envs/audio_motion/rigid_graphs.py) at [7800 and 720 kg/m³](../../../../sensetwin/sensors/audio/pbr_engine/material/si/catalog.py). The [authored metal and wood](../../../../sensetwin/content/audio_geometry/collide.py) are 2700 and 650 kg/m³. Reproducing the run does not validate these presets.

With the native release build on the library search path, reproduce the live trial using a fresh output directory.

```bash
python -u -m scripts.collect --task SenseTwin-Sonic-Collide-v0 \
  --episodes 1 --seed 42 --no-tactile --robot franka_panda \
  --audio-renderer pbr --out "$TRIAL_DIR/pbr"
```

The Panda hand requires disabling the preset tactile pads. The live run reached wave 0 and exited with code 2 before completing an episode. The strict diagnostic was `capture 0 substep 66 (0, (72, 73)) normal exceeds work by 3.18419816036224e-08 J (tolerance 0.0 J)`. None of the 44 tasks completed an explicit PBR episode in this trial.

## Calibration evidence and open limits

The links below locate the closest available evidence. A gap means the inspected sources do not establish applicability to the task. Physical tolerances remain open wherever the reference lacks independent uncertainty or repeatability evidence.

| Check | Available evidence | Missing reference or comparison |
|---|---|---|
| Material and contact | [Authored presets](../../../../sensetwin/sensors/audio/pbr_engine/material/preset/catalog.py) give density, modulus, damping and friction. [Plate calibration](../../../../sensetwin/sensors/audio/pbr_engine/physics/graph/plate_calibration.py) applies fixture profiles. | Trace each specimen, finish and pair to a measurement or applicable publication with units and conditions. Check force, slip, rolling, spin and losses under held-out loads. Direct air excitation needs its own pressure and work evidence. |
| Assembly | [Assembly graph](physics/assembly_graph.md) describes structural coupling. | Check distributed load, port work and opening times against resolved contact histories. A static preload alone cannot identify dynamic separation or air pumping. |
| Deformation | [Soft tasks](../../../../sensetwin/envs/audio_soft/mdp.py) and [sheet models](render/README.md) provide motion and material priors. | Establish local Wipe traction and slip, final distributed loads, strain history, fold or fracture energy and onset against instrumented specimens. |
| Fluid and bubbles | [A01 liquid](../../../../sensetwin/envs/sim2real_bench/aud01_liquid.py) supplies particle motion. Its [surface](../../../../sensetwin/envs/sim2real_bench/aud01_water_surface.py) is a read-only view. The [liquid adapter](../../../../sensetwin/envs/sim2real_bench/aud01_adapter.py) requires independent interval measurements. The [solver tables](../../../../sensetwin/sensors/audio/pbr_engine/data/sim_calibration_tables.json) provide solver response. [Statistical voices](render/physics.md) model bubble sound. | Reconcile prefill and transported volume first. Across held-out impact speeds and depths measure entrained volume, radius distribution, event rate and band energy. Check splash and continuous noise share one power budget. Solver calibration alone cannot set acoustic amplitudes. |
| Particles | [Sonic contents](../../../../sensetwin/envs/audio_contents/env.py) selects granular motion. [A03](../../../../sensetwin/envs/sim2real_bench/aud03_sorting.py) uses empty shells, sand parcels and resolved beads. [Strict fill audio](../../../envs/sim2real_bench/aud03.md#measured-fill-audio) requires verified solver loads and external loss measurements. | Measure size distribution, fill mass, restitution and wall friction. Compare wall impulse, dissipation, event rate and spectrum on unseen trajectories, including an empty control. Check individual pill and bead impacts separately from bulk sand. Class-driven loudness cannot validate sorting. |
| Instrument | [A05](../../../../sensetwin/envs/sim2real_bench/aud05_tuning.py) uses pluck observations for tuning. [Strict string audio](../../../envs/sim2real_bench/aud05.md#measured-string-audio) needs an independently calibrated instrument. The [guitar preset](../../../../sensetwin/sensors/audio/pbr_engine/physics/graph/presets.py) supplies a coupled body model. | Obtain ukulele geometry, string tension, pluck force and displacement, tuning work, bridge mobility, cavity modes and intrinsic losses. Compare pitch, decay and directional radiation independently. Separate radiation from measured total damping. |
| Robot and powered tools | [Action handling](../../../../sensetwin/envs/sim2real_bench/benchmark_actions.py) supplies drive context. | Match actuator, transmission and tool models to electrical input, shaft power, load and speed. Measure idle and loaded spectra and vibration transfer separately from contact reaction. Joint speed alone leaves supplied energy unknown. |
| Space | [Listener model](physics/listener.md) and [spatial tests](../../../../tests/sensors/pbr_engine/test_spatial_render.py) cover direct projection. | Obtain source directivity and surface responses by band. Compare free-field and single-wall impulse responses for arrival, gain, phase and duplicate paths before room decay and crossover tests. |
| Microphone | [Pose contract](../../../../sensetwin/sensors/audio/pbr_engine/core/microphone.py) and [Sim audio fixture](../../../../sensetwin/envs/sim2real_bench/sim26_tasks_audio.py) locate the receiver. | Independently calibrate sensitivity, gain, phase, latency, polar response by frequency and noise for the recorded device. Check source power remains unchanged with receiver count and gain. |

## Tolerance provenance

- [Golden comparator](../../../../tests/sensors/pbr_engine/golden.py) sets absolute and relative diagnostic tolerances of 1e-6 each. Ordinary float32 canaries require exact equality. Neither bounds physical error.
- [Fixture references](regression.md#scene-and-model-contracts) support 2% rail frequency and 25 ms settling agreement, and 2 dB pad landing, 5% port frequency and pressure and 15% low-frequency centroid limits only for the documented fixtures.
- For open checks, record the reference source, device or specimen, units, operating range, measurement uncertainty and repeatability before fixing acceptance bands. Reserve independent conditions for validation. For statistical sources compare multiple seeds and resolutions. For numerical residuals use precision and convergence studies separately from physical uncertainty. Missing or out-of-range evidence leaves formal acceptance blocked.

## Sim-26 strict startup

Run `python -m pytest -q -s tests/envs/test_sim26_strict_startup.py` for the CPU admission checks against the [Bench entry point](../../../../sensetwin/envs/sim2real_bench/run_one.py). Bare `--strict-audio` requires a factory argument on every task. A second check supplies a test factory returning no measurements to inspect independent prerequisites. It checks receiver declarations before calling the strict startup path to isolate configuration gaps. The live runner binds after settling and checks sources first.

```mermaid
flowchart LR
    R[26 official tasks] --> C[Resolve strict configuration]
    C --> M[16 missing observed microphone]
    C --> S[10 variant zero scenes with microphone]
    S --> L[Liquid and fill adapters reject missing measurements]
    S --> P[6 unsupported sources]
    S --> Q[A04 quarantined]
    S --> I[Ukulele lacks measured instrument]
```

The table uses the track and number from each registered ID. The last column identifies physical inputs to establish from the declared interactions. The shared unsupported-source error alone cannot diagnose any particular loss. No measured calibration was supplied. These are 26 setup checks, zero simulated episodes and zero demonstrated successes. The checks stop before controller actions, event synthesis, scoring or recording.

| Task | Setup blocker | Physical evidence still needed |
|---|---|---|
| 3d_01 | No observed mic | Work at both block interfaces |
| 3d_02 | No observed mic | Ceramic mug and rack impact response |
| 3d_03 | No observed mic | Book and shelf sliding loads |
| 3d_04 | No observed mic | Cabinet hinge work and placement impacts |
| 3d_05 | No observed mic | Stem grip and vase contact losses |
| 3d_06 | No observed mic | Mating work for both pen caps |
| 3d_07 | No observed mic | Hinge torque and case damping |
| 3d_08 | No observed mic | Frame and peg support response |
| tac_01 | No observed mic | Chip shard and plate impulses |
| tac_02 | No observed mic | Blade and receptacle insertion work |
| tac_03 | No observed mic | Distributed felt traction across wipe zones |
| tac_04 | No observed mic | Lug, ramp and stop loads |
| tac_05 | No observed mic | Card slip across the read head |
| tac_06 | No observed mic | Slider and pouch coupling beyond jaw load |
| tac_07 | No observed mic | Lid damping beyond tray and table support |
| tac_08 | No observed mic | Closure torque and thread losses |
| aud_01 | Missing liquid calibration | Wall and surface dissipation, crossings and entrainment from the CPU liquid initialized with seed 42 |
| aud_02 | Source binding | Resolve each of six capsule impacts and steel cup radiation |
| aud_03 | Missing fill calibration | Verified solver points, independent sand and bead losses and measured shell response |
| aud_04 | Quarantined | Blade slip work and plate passivity |
| aud_05 | Missing instrument | Settled strings, shaft tension, blade, body and cavity losses and exterior response |
| omni_01 | Source binding | Loaded driver power and screw work |
| omni_02 | Source binding | Module insertion forces and latch release |
| omni_03 | Source binding | Wing and lid snap energy |
| omni_04 | Source binding | Head, pin and cardstock penetration work |
| omni_05 | Source binding | Cell, spring and terminal contact losses |

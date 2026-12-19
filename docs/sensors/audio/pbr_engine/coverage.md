# Acoustic coverage

## Task inventory

The [general and Sonic registry](../../../../sensetwin/envs/registry.py) supplies 18 general and 26 Sonic tasks. The [Sim-26 registry](../../../../sensetwin/envs/sim2real_bench/sim26_registry.py) adds 26. The [historical collection](../../../../sensetwin/envs/sim2real_bench/__init__.py) contains 27 entries. Sim-26 takes precedence for `3d_02_hang_mug` and `aud_01_blind_pouring`, leaving 25 compatibility lookups. Counting the union would overstate the target by 25.

Each row names the first physical evidence to inspect, inferred from task intent. Every formal task also needs material, contact, robot or actuator where present, propagation and receiver checks. A row records scope only. The [collection gate](../../../../scripts/collect_args.py) admits explicit generic PBR only for Sonic Collide. The other 43 generic tasks lack that route. Sim-26 uses its own runner. No row has complete end-to-end physical acceptance recorded here.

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

At `5012ab8c`, the [startup test](../../../../tests/sensors/audio/test_generic_pbr_startup.py) exercises the collector with one world, seed 42, one requested episode, the Panda hand and explicit PBR. Run `python -m pytest -q -s tests/sensors/audio/test_generic_pbr_startup.py` to see the collector diagnostic for each registered ID. The test stops before simulation.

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
| Rigid specimen and support USD bindings | All except HangMug | Bounce, Place, Roll, RollRamp, Scrape, Slide, Spin |
| Rigid specimen USD binding | — | Stir |
| Local traction and slip history | — | Latch, Peel, SheetCrumple, SheetDrag, SheetFold, SheetRub, SoftCompress, SoftStretch, SoftTwist, Tear, Wipe |
| Striker and fixture rail models | — | Tap |
| No further declaration gap reported | HangMug | Fill, GranularPour, Pour, Shake, Slosh |

For the six tasks in the last row, the test separately checks both USD assets against the Collide geometry contract. HangMug uses a mug and hook. The other five use cup and basin wrappers. Both assets in each pair lack the collision surface expected by that contract. Adding microphones alone would therefore admit no additional task.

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
| Fluid and bubbles | [A01 surface](../../../../sensetwin/envs/sim2real_bench/aud01_water_surface.py) and [solver tables](../../../../sensetwin/sensors/audio/pbr_engine/data/sim_calibration_tables.json) provide simulated motion and solver response. [Statistical voices](render/physics.md) model bubble sound. | Reconcile prefill and transported volume first. Across held-out impact speeds and depths measure entrained volume, radius distribution, event rate and band energy. Check splash and continuous noise share one power budget. Solver calibration alone cannot set acoustic amplitudes. |
| Particles | [Sonic contents](../../../../sensetwin/envs/audio_contents/env.py) selects granular motion. [A03](../../../../sensetwin/envs/sim2real_bench/aud03_sorting.py) uses empty, sand and bead classes with scripted emission. | Measure size distribution, fill mass, restitution and wall friction. Compare wall impulse, dissipation, event rate and spectrum on unseen trajectories, including an empty control. Check individual pill and bead impacts separately from bulk sand. Class-driven loudness cannot validate sorting. |
| Instrument | [A05](../../../../sensetwin/envs/sim2real_bench/aud05_tuning.py) emits a fixed pluck allowance. The [guitar preset](../../../../sensetwin/sensors/audio/pbr_engine/physics/graph/presets.py) supplies a coupled body model. | Obtain ukulele geometry, string tension, pluck force and displacement, tuning work, bridge mobility, cavity modes and intrinsic losses. Compare pitch, decay and directional radiation independently. Separate radiation from measured total damping. |
| Robot and powered tools | [Action handling](../../../../sensetwin/envs/sim2real_bench/benchmark_actions.py) supplies drive context. | Match actuator, transmission and tool models to electrical input, shaft power, load and speed. Measure idle and loaded spectra and vibration transfer separately from contact reaction. Joint speed alone leaves supplied energy unknown. |
| Space | [Listener model](physics/listener.md) and [spatial tests](../../../../tests/sensors/pbr_engine/test_spatial_render.py) cover direct projection. | Obtain source directivity and surface responses by band. Compare free-field and single-wall impulse responses for arrival, gain, phase and duplicate paths before room decay and crossover tests. |
| Microphone | [Pose contract](../../../../sensetwin/sensors/audio/pbr_engine/core/microphone.py) and [Sim audio fixture](../../../../sensetwin/envs/sim2real_bench/sim26_tasks_audio.py) locate the receiver. | Independently calibrate sensitivity, gain, phase, latency, polar response by frequency and noise for the recorded device. Check source power remains unchanged with receiver count and gain. |

## Tolerance provenance

- [Golden comparator](../../../../tests/sensors/pbr_engine/golden.py) sets absolute and relative diagnostic tolerances of 1e-6 each. Ordinary float32 canaries require exact equality. Neither bounds physical error.
- [Fixture references](regression.md#scene-and-model-contracts) support 2% rail frequency and 25 ms settling agreement, and 2 dB pad landing, 5% port frequency and pressure and 15% low-frequency centroid limits only for the documented fixtures.
- For open checks, record the reference source, device or specimen, units, operating range, measurement uncertainty and repeatability before fixing acceptance bands. Reserve independent conditions for validation. For statistical sources compare multiple seeds and resolutions. For numerical residuals use precision and convergence studies separately from physical uncertainty. Missing or out-of-range evidence leaves formal acceptance blocked.

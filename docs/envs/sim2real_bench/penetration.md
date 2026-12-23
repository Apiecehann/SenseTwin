# A04 blade and patty diagnostic

**Exclude A04 from trusted physical baselines until the physical audit passes and the asset properties are verified.** Both seed 42 variant zero Xense runs completed the scripted transfer in 1,260 intervals. The controller's success predicate cannot certify physical validity.

| Check | Observation |
| --- | --- |
| Eager headless, audio off | Final target distance 26.05 mm. During placement the patty origin reached 3.03 mm below the target floor at step 794. |
| Eager preview, contact probe | Final target distance 24.15 mm. All loads verified. The first source plate deficit was 0.266 mJ at step 295 substep 2. |
| Preview lift | At step 458 substep 9, near-axial overlap reached 0.892 mm on a 0.46 mm blade and lateral heel overlap reached 6.314 mm. The loaded normal reversed between step 458 substep 7 and step 459 substep 11. |

The earlier trajectory tested with the probe from `97260125` struck the disc on descent. It showed 1.478 mm of near-axial overlap, a loaded normal reversal at step 277 substep 19, and a source plate deficit of 0.410 mJ at step 299 substep 2. Withdrawal timed out at step 946.

These historical deficits describe a zero-response probe. They provide no estimate of upstream error and impose no limit on prescribed acoustic loads.

The [A04 graph migration](audio_events.md#a04-graph-binding) keeps penetration, material calibration and passivity under separate review. Penetration is a task mechanics diagnostic and does not determine acoustic engine quality. Report missing Newton inputs separately from graph energy residuals. Neither a balanced graph nor exact acoustic replay clears any of these checks. Repeat the probe and verified preview on newly captured motion. Mark unavailable hardware or skipped runs as unverified.

The slotted blade must straddle the wooden foot while the two tines pass under the recessed face. Review the measured poses as well as the contact report. A command at the gripper includes compliance and slip, so its displacement does not measure the gap at the tines. The 26 g beech disc's turned profile encloses about 5.47 cm³, implying about 4,760 kg/m³. Check its mass and construction against the specimen before treating the transfer as a physical reference.

The expert uses tip feedback during descent to stay clear of the disc until the plate supports the blade. It starts force tracking at the measured touchdown height. Placement uses a slow final descent without accumulating downward position error during the approach. Withdrawal ends inside the plate so the heel clears the rim before retraction.

```mermaid
flowchart LR
    Tip[Measured blade tip] --> Entry[Descend outside disc]
    Entry -->|Plate force| Glide[Slide under disc]
    Glide --> Carry[Carry to target]
    Carry --> Set[Lower onto target]
    Tip --> Set
    Set --> Exit[Withdraw inside rim]
    Exit --> Lift[Retract]
```

Run `$env:SENSETWIN_A04_PROBE='1'` followed by `.venv/Scripts/python.exe -m pytest -s tests/envs/test_a04_penetration.py` in PowerShell with CUDA and Xense available. This exercises the scripted variant zero preview with seed 42 and eager physics, without recording video. Exact contact times can vary.

```mermaid
flowchart LR
    Solver[Native solver distances] --> Join[Match captured solver rows per substep]
    Bench[Bench point evidence] --> Join
    Bench -.-> Audit[Optional signed rigid work]
    Join --> Loads[Simultaneous compressive loads]
    Join --> Geometry[Blade frame gaps and normal reversals]
    Loads --> Report[Episode report]
    Geometry --> Report
    Audit --> Report
```

The probe reports zero-based control steps and solver substeps. It counts simultaneous blade-patty, blade-plate and patty-plate compression on the same plate. A negative signed gap indicates overlap even if no force acts.

The deepest gap is along the contact normal. A lateral gap can exceed blade thickness without crossing the blade. The probe flags compressed near-axial overlap deeper than the blade thickness and checks for a loaded patty-to-blade normal changing from downward to upward for the same collider pair. A reversal could follow motion around an edge, and a crossing between samples could leave no loaded contacts. Neither observation alone resolves tunnelling. The probe checks collision proxies, which omit the rendered bevels.

If the controller stops early, the report covers only completed intervals. Check transfer success, load evidence and geometry independently of the [optional work report](../../sensors/audio/README.md#rigid-work-diagnostics). The default CPU tests exercise synthetic contacts.

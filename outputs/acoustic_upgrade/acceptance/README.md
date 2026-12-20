# Formal acoustic acceptance on 2026-12-20

All 70 configurations loaded, their environment classes resolved and Gym registration succeeded. The 25 compatibility IDs are excluded. No environment was instantiated for an episode. Physical acceptance remains open for all 70.

| Suite | Registered and probed | Rejected at setup | Reached construction boundary | GPU episodes run |
| --- | ---: | ---: | ---: | ---: |
| General | 18 | 18 | 0 | 0 |
| Sonic | 26 | 25 | 1 | 0 |
| Sim | 26 | 26 | 0 | 0 |

[Matrix](matrix.json) retains each task's actual test output in diagnostics. The primary check and required evidence are review priorities from the [coverage inventory](../../../docs/sensors/audio/pbr_engine/coverage.md). Asset declarations and hints do not establish source availability. The default contact audit examines raw configurations before collector setup. It reports gaps even for Collide because the collector enables contact capture later. Bench uses a separate strict path.

## What blocked the trials

- Explicit PBR with Panda, seed 42 and tactile disabled stopped on 43 missing observed PBR microphone configurations. Separate asset checks exposed missing specimen and support collision surfaces on HangMug, Fill, Pour, Shake, Slosh and GranularPour. Resolve the per-task geometry, materials and load bindings in the matrix before launch.
- Collide alone reached the intercepted constructor. First rerun the [single-episode command](../../../docs/sensors/audio/pbr_engine/coverage.md#generic-collection-startup) on a free GPU with a fresh destination. Inspect signed work at substep 66 and reconcile material densities. These are historical concerns from the inventory. This run did not reproduce the prior energy failure.
- All 26 Bench commands rejected a bare strict flag. With a factory supplying no measurements the CPU fixture checked microphones first. Sixteen lacked an observed mic. A01, A03 and A05 requested liquid, fill and instrument data respectively. A02 and five Omni tasks lack supported source bindings. A04 shares their error and still needs passivity evidence. The live runner can encounter source errors first.
- For every task, verify loads and source work against independent evidence, then obtain a fresh GPU episode with synchronized receiver output, online features, replay and task score. Include actuator work where applicable. Record calibration uncertainty and held-out comparison before assigning physical acceptance.

## Recording and verification

The [generic v5 archive](../../../docs/learning/recording/replay_audio.md) requires resolved ordered microphone models and the acquisition seed. Re-export earlier archives from original evidence or recapture when those inputs are unavailable. The replay fixture preserved scene seed 13 and acquisition seed 37 and reproduced live features exactly with a two-channel float32 probe. Bench strict recording has separate tests. No historical episode was converted or compared.

The 13 suites listed under passed_by_suite passed 215 tests in 73.37 s with one Torch deprecation warning. These include expected rejections and synthetic Slide, A01, A03 and A05 fixtures. Tests started at ddee7442. The registry check ran at 0f6a0cac after a concurrent room propagation change. This is a focused CPU check across a working tree under development.

To repeat from the repository root in PowerShell with the release library directory first on PATH, a task-local temporary directory and both OMP_NUM_THREADS and OPENBLAS_NUM_THREADS set to 1, use the following commands. The audit emits the base inventory. The matrix additionally joins the captured startup output by task ID and checks registry.load_env, registry.register_all and Gym membership.

```powershell
$dir = 'outputs/acoustic_upgrade/acceptance'
$report = Get-Content "$dir/matrix.json" -Raw | ConvertFrom-Json
$suites = $report.passed_by_suite.PSObject.Properties.Name
$files = $suites | ForEach-Object { $_.Replace('.', '/') + '.py' }
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -q -s @files
.venv/Scripts/python.exe -m scripts.audit_acoustic_tasks "$env:TEMP/base.json"
```

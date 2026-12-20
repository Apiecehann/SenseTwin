# A05 performance baseline

Measured on Windows with Intel Core Ultra 7 265K, RTX 5070 12 GiB, Python 3.12.14, NumPy 2.5.5, Torch 2.15.0+cu132, Warp 1.20.0 and OVRTX 0.6.0. The checkout started at b4a0e1e69ec0249c6af8057ad1006739766bbf60. Bench verification controls changed concurrently. Use the second pair under paired/ for source identification. The first pair and camera run predate source stamping. Timings are wall seconds using perf_counter. OS and driver caches were left intact.

## Reproduction

Use a new output directory. The external fixture outputs/pbr_acoustic_preview/empirical/a05_tuned/final/seed42/strict_audio.npz must be present. The fixture checks the embedded model digest. Check the prescribed digest and pressure hashes against solve.json. In PowerShell from the repository root, using a fresh scratch directory for runtime artifacts, run the following.

```powershell
$root = $PWD.Path
$env:PYTHONPATH = $root
$env:PATH = "$root/build/native/Release;$env:PATH"
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = 1
$env:PYTHONDONTWRITEBYTECODE = 1
$env:TEMP = $env:TMP = 'C:\temp\SenseTwin\phase0_time'
New-Item -ItemType Directory -Path $env:TEMP -ErrorAction Stop
$out = "$root/outputs/acoustic_upgrade/phase0/timing-rerun"
$python = "$root/.venv/Scripts/python.exe"
& $python -m tests.envs.benchmark_a05 $out solve
Push-Location $env:TEMP
try {
    foreach ($mode in 'on','off','camera') {
        & $python -m tests.envs.benchmark_a05 $out $mode
    }
    foreach ($mode in 'off','on') {
        & $python -m tests.envs.benchmark_a05 "$out/paired" $mode
    }
} finally {
    Pop-Location
}
```

Remove the fresh scratch directory after the processes exit and restore shell environment settings. The measured first pair had failed probes in between runs. Reproduction omits these probes.

## Frozen CPU trajectory

The first 240,000 samples at 48 kHz of the prescribed semitone trajectory include the first stroke at samples 225743–226699. One restored session per width, in table order. Both outputs have identical SHA-256. Preparation took 209 ms and restore took 69 and 68 ms respectively. Each timer covers only StringSession.render. Warm statistics exclude the first call.

| Samples per call | Calls | First ms | Warm median ms | Warm P95 ms | Total s | Wall s per audio s |
|---|---:|---:|---:|---:|---:|---:|
| 200 | 1200 | 32.71 | 32.34 | 40.65 | 39.940 | 7.988 |
| 1600 | 150 | 260.12 | 261.58 | 321.17 | 40.626 | 8.125 |

Use each row as its own 1× reference for matched reruns. A single pass cannot resolve a 1.7% difference. The historical 241.419 s median in more_perf_cpu/a05.json covers all 22 s with four strokes and longer decay. Its 10.97 wall s per audio s illustrates why a prefix cannot predict a full episode.

## Scripted seed 42

Each process builds the A05 preview environment, resets, settles eight ticks and executes ten controller steps (one third of a second). Each step includes control, physics, contact collection, optional mic publication and sensed read or optional camera preview, contact drain and final CUDA synchronization. Warm statistics use steps 2–10. Setup, recording finalization, deep verification, disk export, encoding, shutdown and task scoring are outside step totals.

Both arms retain preview contact observation. Omitting it triggered the backend occupancy_substep_capacity (256) error. Off measures the shared preview path without strict strings. On adds the empirical instrument at 200 samples per substep and one microphone observation per 1600 samples. The on prefix is silent, before the first stroke. Matching seeds and script clocks do not prove identical live trajectories.

The camera run requests 640×480 path tracing, four samples, denoising and wrist views, with strict strings off. The preview declarations included a microphone requiring PBR evidence, so the probe explicitly selects RGB and depth and checks for nonempty sensed data and observer frames. First camera read took 2.101 s inside the first step. Camera and audio together remain unmeasured.

| Run | Build + reset + bind s | First step ms | Warm median ms | Warm P95 ms | Ten steps s |
|---|---:|---:|---:|---:|---:|
| First off | 9.505 | 141.38 | 67.66 | 78.78 | 0.780 |
| First on | 9.541 | 435.41 | 340.87 | 354.92 | 3.522 |
| Camera | 25.776 | 2252.74 | 188.12 | 205.58 | 3.960 |
| Paired off | 9.503 | 134.90 | 60.74 | 68.10 | 0.691 |
| Paired on | 9.642 | 408.27 | 342.29 | 354.23 | 3.509 |

The two online model digests differ. The isolated solver fixture supplies the byte-identical input for partition comparisons. Both live recordings passed explicit pressure and feature replay. The first microphone publication and sensed read alone took 0.394 and 0.345 ms, nested inside the first step after substep synthesis. For the paired run, environment build through the first completed step sums to about 10.05 s, excluding imports and untimed setup between stages.

## Relative budgets

Use the source-stamped pair as the baseline. Ten-step incremental cost is 2.817 s using unrounded data (282 ms per step). The first pair gave 2.742 s. Compare future deltas to 2.817 s under matched conditions and report the off cost separately. A 30 Hz wall-time target would allow 33.33 ms for the entire step. Even the off median exceeds this, so audio speedup alone cannot establish real time.

For online production accounting, ten steps plus in-memory finalization took 3.510 s, including 1.71 ms for finalization. Explicit development replay adds 2.663 s, bringing the sum to 6.173 s (1.76×). The first pair added 2.708 s. These exclude archive writes and use explicit verification independent of save policy. No full live episode, host or device memory peak, or release threshold is established here.

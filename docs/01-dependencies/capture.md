## 12. The window a scene build records its graph in

`NewtonManager._capture_or_defer_graph` captures the physics graph with `wp.ScopedCapture()`. Its defaults are a
`cudaStreamCaptureModeThreadLocal` capture on Warp's **device stream** — and that stream is a *blocking* stream, so
CUDA binds it to the legacy stream for the life of the capture and judges every call that lands in the window against
rules written for a stream nothing else may touch. One such call invalidates the capture, and the failure surfaces at
the **next** Warp launch:

```
Warp CUDA error 901: operation failed due to a previous error during capture
```

The window is not short: it is where a scene build's kernels are loaded, so it is open while the build, the renderer,
the asset layer and the allocator all do their work. A scene build that fails this way leaves `NewtonManager` holding a
live builder, solver and state, and under this stack's one-live-simulation rule every later build in that process then
fails on `A prim already exists` — which is why one invalidated capture reads as ten failures and an error.

## What the window refuses, measured

Each row opens a fresh capture on that stream and mode, performs one call from the *capturing thread* inside it, and
reads the driver's capture status (`cuStreamIsCapturing`) before launching a Warp kernel. `invalidated` means the
kernel launch that follows is refused with error 901. Method, so a reader can repeat it: open
`wp.ScopedCapture(stream=…, capture_mode=…)` for the row, call the listed API inside the block, read the status again,
and note whether the launch after it raises. `tests/deps/test_newton_capture.py` commits the two rows this module
depends on (the defaults, and the last row); the rest were measured the same way on RTX 5070, driver 13.4, CUDA runtime
12.9, Warp 1.17.0.

| capture stream | mode | pageable H2D `cudaMemcpy` | `cudaFree(0)` | a torch op |
|---|---|---|---|---|
| device stream (blocking) | `THREAD_LOCAL` — **the defaults** | refused 906, invalidated | refused 900, invalidated | raises, window survives |
| device stream (blocking) | `RELAXED` | refused 906, invalidated | accepted | raises, window survives |
| `wp.Stream(device)` (also blocking) | either | refused 906, invalidated | refused 900 / accepted under `RELAXED` | raises, window survives |
| driver-created non-blocking | `THREAD_LOCAL` | accepted | refused 900, invalidated | raises, window survives |
| driver-created non-blocking | `RELAXED` | accepted | accepted | raises, window survives |

Two traps are visible in that table. `wp.Stream(device)` is **not** a non-blocking stream — a stream has to be created
with `CU_STREAM_NON_BLOCKING` for this. And `RELAXED` alone is not enough: it tolerates `cudaFree(0)` (the lazy
initialization of a runtime library) but not a pageable upload, which is refused on the *stream* rather than by the
mode. Only the last row survives every call measured.

## The failure, reproduced

One pageable upload at the top of the captured simulate body is enough to reproduce the suite's failure on the play
scene, deterministically. Method: build `MoveCupEnv` at two environments as the appearance file does, with the first
call of the captured body performing a `cudaMemcpy` of 256 bytes from pageable host memory. With the manager's own
capture call in place, the copy returns **906** and `MoveCupEnv(cfg)` raises `Error launching kernel:
compute_shape_aabbs on device cuda:0: Warp CUDA error 901`. With `deps.newton_capture` applied, the same copy returns
**0** in the same window, the scene builds, and three steps of it run.

## What this module does

`deps/newton_capture.py` reopens the standard window with that last row's configuration: a fresh non-blocking stream,
in relaxed mode, created through the **driver API** (`nvcuda.dll` / `libcuda.so.1`), applied around Newton's own
capture call so its decision of *whether* to capture and *what* to record is untouched.

Newton already has this configuration — `_capture_relaxed_graph`, which states the reason plainly ("A blocking stream
synchronises implicitly with legacy stream 0 ... Create a non-blocking stream: no implicit sync with legacy stream 0").
Two things keep it from covering this case: it is only taken when a USD-RT stage is present, and it loads
`libcudart.so.12` **by name**, which does not exist on Windows, so on this platform it returns early and every capture
uses the standard window. Reaching for the driver API instead is what makes the configuration available here.

## The tier that keeps its own window

The gel pad's coupled manager records differently enough in this window that its readings move, so it is handed the
manager's own capture call back rather than recording in the new one. Measured, on
`tests/integration/test_tactile_pad_carry.py::test_the_pads_read_nothing_until_the_close_meets_the_cube_and_the_grip_carries_it`:
with the window applied the pad's markers move **0.2668 mm** against their **0.1 mm** bound ("the gel being dragged by
its frame rather than deformed by a contact"), and without it the file's cases pass. Bisected once: a **non-blocking**
stream with Warp's own `THREAD_LOCAL` mode (no mode change at all) moves the same reading the same way, so it is the
stream, not the mode, and the mechanism is open. Two pad cases were re-run after the carve-out and both pass.

That also means the suite's protection here is per tier, not global: a scene built on the coupled manager still records
in the window the rest of this note calls fragile. It is recorded as a limit rather than guessed at, and the tier's own
readings are what say so.

## What does not change

* The same `simulate()` runs, once, so the scene advances exactly as it did: no warm-up step, no re-run.
* The same operations are recorded, for the tier the window is applied to. The stream is used for *recording* only; at
  replay the graph runs on whatever stream `wp.capture_launch` is given, which is the device stream as before. The
  committed test replays a window's graph after zeroing its array and asserts the value the recorded kernel writes, so
  an empty or mis-streamed capture fails the test rather than silently stopping physics.
* A failed capture still raises, as it did: this changes the window, not the error handling.
* A nested capture is left to `wp.ScopedCapture` itself; a second window inside the first would be a second graph, not
  the one the build asked for.
* The coupled pad tier is not reached at all (the section above).

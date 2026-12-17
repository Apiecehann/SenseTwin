"""Run a repeat render in a fresh process with isolated runtime state."""
from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import traceback

REPEAT_TIMEOUT_S = 600.0


def isolated_repeat_render(manifest, pcm_path, temporary):
    """Return channel hashes from a spawned, independent render worker."""
    receiver, sender = mp.get_context("spawn").Pipe(duplex=False)
    process = mp.get_context("spawn").Process(
        target=_repeat_worker, args=(manifest, pcm_path, temporary, sender))
    try:
        process.start()
        sender.close()
        return _repeat_result(receiver)
    finally:
        sender.close()
        receiver.close()
        _stop_process(process)


def _repeat_result(receiver):
    if not receiver.poll(REPEAT_TIMEOUT_S):
        raise TimeoutError("repeat render worker timed out")
    payload = receiver.recv()
    if not payload.get("ok"):
        raise RuntimeError(payload["error"])
    return payload["sha256"]


def _stop_process(process):
    if process.pid is None:
        return
    _terminate_if_alive(process)
    process.join(timeout=5)


def _terminate_if_alive(process):
    if not process.is_alive():
        return
    process.terminate()
    process.join(timeout=5)
    if process.is_alive():
        process.kill()
        process.join(timeout=5)


def _repeat_worker(manifest, pcm_path, temporary, sender):
    try:
        _isolated_environment(temporary)
        from scripts.benchmark_sonic_collide_render import (
            REPO_ROOT, measure_wav, streaming_renderer,
        )
        from sensetwin.learning.visualization.render_driver import (
            finalize_observation_render,
        )
        finalize_observation_render(
            manifest.observation_path, str(pcm_path),
            renderer=streaming_renderer(REPO_ROOT), apply_manifest=manifest)
        duration = manifest.n_samples / manifest.sample_rate
        hashes = measure_wav(pcm_path, duration)["sha256"]
        sender.send({"ok": True, "sha256": hashes})
    except BaseException:
        sender.send({"ok": False, "error": traceback.format_exc()})
    finally:
        sender.close()


def _isolated_environment(temporary):
    temporary = Path(temporary).resolve()
    temporary.mkdir(parents=True, exist_ok=True)
    for name in ("TEMP", "TMP", "SENSETWIN_BENCHMARK_TEMP"):
        os.environ[name] = str(temporary)

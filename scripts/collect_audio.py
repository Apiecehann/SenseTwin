"""Audio dubbing and diagnostic artifacts for collection."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from scripts.collect_setup import CollectionSetup
from scripts.collect_wave import CollectionSession
from scripts.video_export import _ffmpeg_executable


def export_audio(
    setup: CollectionSetup,
    session: CollectionSession,
    silent_video: Path,
) -> dict[str, Any]:
    """Dubs and renders audio after the simulator has been released."""
    if getattr(setup.args, "audio_renderer", "worldsonus") == "pbr":
        return _pbr_audio_artifacts(setup, silent_video)
    driver = setup.paths.audio / "contact_driver.npz"
    if not driver.is_file():
        return {}
    return _audio_artifacts(setup, session, silent_video, driver)


def _pbr_audio_artifacts(
    setup: CollectionSetup,
    silent_video: Path,
) -> dict[str, Any]:
    from sensetwin.learning.visualization.replay_audio import (
        render_observation_file,
    )

    observation = setup.paths.audio / "audio_observation.npz"
    automatic = setup.paths.audio / "automatic_contacts.npz"
    substeps = setup.paths.audio / "contact_substeps.npz"
    rendered = setup.paths.audio / "rendered.wav"
    video = setup.paths.root / "video_pbr.mp4"
    render = render_observation_file(
        observation, rendered, automatic_path=automatic, world=0)
    subprocess.run(_mux_command(silent_video, rendered, video), check=True)
    return {
        "strategy": "pbr",
        "observation_file": str(observation),
        "automatic_contacts_file": str(automatic),
        "rendered_wav": str(rendered),
        "video_pbr": str(video),
        "render": render,
        **({"contact_substeps_file": str(substeps),
            "contact_substeps_bytes": substeps.stat().st_size}
           if substeps.is_file() else {}),
    }


def _mux_command(silent_video: Path, rendered: Path, video: Path) -> list[str]:
    return [
        _ffmpeg_executable(),
        "-nostdin", "-y", "-loglevel", "error",
        "-i", str(silent_video), "-i", str(rendered),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2",
        "-shortest", str(video),
    ]


def _audio_artifacts(
    setup: CollectionSetup,
    session: CollectionSession,
    silent_video: Path,
    driver: Path,
) -> dict[str, Any]:
    stats: dict[str, Any] = {"contact_driver": str(driver)}
    waveform = None
    if setup.args.dub_audio:
        report, waveform = _dub_audio(setup, silent_video, driver)
        stats["worldsonus"] = report
    if session.ep0_mel_cols:
        _render_audio_diagnostic(setup, session, waveform)
    return stats


def _dub_audio(
    setup: CollectionSetup,
    silent_video: Path,
    driver: Path,
) -> tuple[dict[str, Any], np.ndarray | None]:
    from scripts.dub_audio import dub_episode

    print(
        "[sensetwin.collect] Running WorldSonus 48 kHz dubbing...",
        flush=True,
    )
    report = dub_episode(
        silent_video,
        driver,
        setup.paths.audio,
        out_mp4=setup.paths.root / "video_dubbed.mp4",
        task_id=str(setup.args.task),
    )
    return report, _read_waveform(report["wav_path"])


def _read_waveform(path: str) -> np.ndarray | None:
    try:
        from scipy.io import wavfile

        _, waveform = wavfile.read(path)
    except Exception:
        return None
    values = waveform.astype(np.float32)
    if values.ndim == 2:
        return values.mean(axis=1)
    return values


def _render_audio_diagnostic(
    setup: CollectionSetup,
    session: CollectionSession,
    waveform: np.ndarray | None,
) -> None:
    from sensetwin.sensors.audio.audio_sensor import (
        render_audio_diagnostic,
    )

    render_audio_diagnostic(
        np.asarray(session.ep0_time_trace, dtype=np.float32),
        np.asarray(session.ep0_force_trace, dtype=np.float32),
        np.stack(session.ep0_mel_cols, axis=1),
        wav_mono=waveform,
        title=(
            f"{setup.args.task} | Contact Force + Audio / "
            "WorldSonus 48 kHz"
        ),
        out_path=(
            setup.paths.visuals / "audio_contact_diagnostic.png"
        ),
    )

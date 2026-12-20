"""Audio dubbing and diagnostic artifacts for collection."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any


from scripts.collect_setup import CollectionSetup
from scripts.collect_wave import CollectionSession
from scripts.video_export import _ffmpeg_executable


def export_audio(
    setup: CollectionSetup,
    session: CollectionSession,
    silent_video: Path,
) -> dict[str, Any]:
    """Dubs and renders audio after the simulator has been released."""
    if getattr(setup.args, "no_audio", False):
        return {}
    if setup.args.audio_renderer != "pbr":
        raise ValueError("contact audio requires PBR")
    return _export_pbr(setup, silent_video)


def _export_pbr(setup, silent_video):
    result = _pbr_audio_artifacts(setup, silent_video)
    if setup.args.dub_audio:
        from scripts.dub_audio import dub_episode
        result["worldsonus"] = dub_episode(
            silent_video, result["rendered_wav"], setup.paths.audio,
            out_mp4=setup.paths.root / "video_dubbed.mp4",
            task_id=str(setup.args.task), prompt=setup.args.audio_prompt)
    return result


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
        observation, rendered, automatic_path=automatic, world=0,
        rigid_work=getattr(setup.args, 'rigid_work', 'off'))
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

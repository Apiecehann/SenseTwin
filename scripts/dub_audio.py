"""Optional WorldSonus postprocessing from a PBR stereo WAV."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensetwin.paths import REPO_ROOT

WS_ROOT = Path(os.environ.get(
    "WORLDSONUS_ROOT", REPO_ROOT / "third-party" / "worldsonus-physics"))
WS_PYTHON = WS_ROOT / (
    ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")


_WS_WORKER = Path(__file__).with_name("dub_audio_worker.py")


def dub_episode(
    video_path: str | Path,
    physical_path: str | Path,
    out_dir: str | Path,
    *,
    out_mp4: str | Path | None = None,
    task_id: str | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    """Condition the model on exported pressure and preserve the input."""
    physical = Path(physical_path).resolve()
    _validate_input(physical, Path(out_dir).resolve())
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    request = {
        "video": str(Path(video_path).resolve()),
        "physical": str(physical),
        "out_dir": str(out),
        "out_mp4": str(Path(out_mp4).resolve()) if out_mp4 else None,
        "task_id": task_id,
        "prompt": prompt,
    }
    if not WS_PYTHON.is_file():
        raise FileNotFoundError(f"Missing WorldSonus Python at {WS_PYTHON}")
    subprocess.run(
        [str(WS_PYTHON), str(_WS_WORKER), str(WS_ROOT)],
        input=json.dumps(request), text=True, check=True)
    return json.loads((out / "audio_report.json").read_text("utf-8"))


def _validate_input(physical, out):
    if physical.suffix.lower() != ".wav":
        raise ValueError("WorldSonus requires the PBR WAV")
    if physical == out / "worldsonus.wav":
        raise ValueError("PBR input conflicts with model output")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--physical", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out-mp4", type=Path)
    parser.add_argument("--task-id")
    parser.add_argument("--prompt")
    args = parser.parse_args(argv)
    dub_episode(args.video, args.physical, args.out_dir,
                out_mp4=args.out_mp4, task_id=args.task_id, prompt=args.prompt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

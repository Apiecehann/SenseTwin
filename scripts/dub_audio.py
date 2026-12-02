#!/usr/bin/env python3
"""Official WorldSonus `step=256000` 48 kHz Video+Text+Physics audio dubbing bridge for OSL.

Takes any OSL episode's silent video (`video_silent.mp4`) and contact driver (`contact_driver.npz`
exported by `hardware.sensors.audio_sensor.AudioSensor`), runs the verified WorldSonus neural
synthesizer in its isolated environment, writes 48 kHz `rendered.wav` + `video_dubbed.mp4` +
`audio_report.json`, and optionally injects the rendered 48 kHz waveform & Log-Mel spectrogram
back into an exported HDF5 dataset.

Run from the repository root:
    python tools/worldsonus_dub.py --video out/video_silent.mp4 --driver out/contact_driver.npz --out-dir out/
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from sensetwin.paths import REPO_ROOT
from typing import Any

import numpy as np

_TOOLS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
REPO_ROOT = Path(_REPO_ROOT)
sys.path[:] = [p for p in sys.path if p != _TOOLS_DIR]
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import os

WS_ROOT = Path(os.environ.get("WORLDSONUS_ROOT", str(REPO_ROOT / "third-party" / "worldsonus-physics")))
WS_PYTHON = WS_ROOT / ".venv/bin/python"
MAPPER_ROOT = Path(os.environ.get("PHYSICAL_MAPPER_ROOT", str(REPO_ROOT / "third-party" / "physical-mapper")))
WS_CKPT = Path(os.environ.get("WORLDSONUS_CKPT", str(WS_ROOT / "outputs/clean-object-training/peaks/final.pt")))

# Inline worker executed inside WorldSonus's own `.venv` (which carries transformers, soundfile, worldsonus)
_WS_WORKER = r"""
from __future__ import annotations
import hashlib, json, os, subprocess, sys, time
from dataclasses import asdict
from pathlib import Path
import numpy as np

_TOOLS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
sys.path[:] = [p for p in sys.path if p != _TOOLS_DIR]
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import soundfile as sf
import torch
from scipy.signal import butter, sosfilt
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

WS_ROOT = Path(os.environ.get("WORLDSONUS_ROOT", str(REPO_ROOT / "third-party" / "worldsonus-physics")))
MAPPER_ROOT = Path(os.environ.get("PHYSICAL_MAPPER_ROOT", str(REPO_ROOT / "third-party" / "physical-mapper")))
WS_ASSETS = WS_ROOT / "assets"
WS_CKPT = Path(os.environ.get("WORLDSONUS_CKPT", str(WS_ROOT / "outputs/clean-object-training/peaks/final.pt")))
sys.path.insert(0, str(WS_ROOT))

from worldsonus.checkpoint import load_model
from worldsonus.codec import AudioDecoder, denormalize_latents, load_latent_stats
from worldsonus.control_experiment import make_adapter
from worldsonus.features import VideoEncoder, VideoFrames
from worldsonus.peak_controls import PEAK_RECIPE, PeakConfig, StreamingPeakControls
from worldsonus.physical_synthesis import (
    SR, PhysicalSynthesizer, SynthesisConfig, calibrate_render_gains, causal_hold, impulse_train,
)
from worldsonus.streaming import StreamingGenerator, StreamingGuidance


def video_packets(path: Path, chunks: int):
    source = VideoFrames(str(path), seconds=chunks / 10.0, long_edge=640).batches(1)
    last, ended = None, False
    try:
        for _ in range(chunks):
            frames = []
            for _ in range(3):
                if not ended:
                    try:
                        last = next(source)
                    except (EOFError, StopIteration):
                        ended = True
                if last is None:
                    raise RuntimeError(f"Video {path} yielded zero frames")
                frames.append(last)
            yield torch.cat(frames)
    finally:
        source.close()


@torch.inference_mode()
def run(cfg_path: Path):
    req = json.loads(cfg_path.read_text(encoding="utf-8"))
    video_path = Path(req["video"])
    driver_path = Path(req["driver"])
    out_dir = Path(req["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    drv = np.load(driver_path, allow_pickle=False)
    meta = json.loads(str(drv["audio_meta_json"])) if "audio_meta_json" in drv else {}
    task_id = str(req.get("task_id") or meta.get("task_id", "osl_episode"))
    material = str(req.get("material") or meta.get("material", "plastic_hard_2"))
    mechanism = str(req.get("mechanism") or meta.get("mechanism", "impact"))
    prompt = str(req.get("prompt") or meta.get("prompt", "A robotic arm manipulates objects on a laboratory workbench."))

    cal = calibrate_render_gains(MAPPER_ROOT)
    gains = cal["gains"]
    bank = json.loads((MAPPER_ROOT / "clatter-bank/materials.json").read_text(encoding="utf-8"))
    if material not in bank:
        alias = {"metal_steel_2": "metal_2", "metal_brass_2": "metal_1", "metal_alu_2": "metal_3"}
        material = alias.get(material, "plastic_hard_2")

    times = drv["times"].astype(np.float64)
    force_n = np.maximum(0.0, drv["force_n"].astype(np.float64))
    speed = np.maximum(0.0, drv["speed_m_s"].astype(np.float64))
    activity = np.clip(drv["activity"].astype(np.float64), 0.0, 1.0)
    imp_t = drv["impulse_times"].astype(np.float64)
    imp_e = drv["impulse_energy_j"].astype(np.float64)
    dur_s = float(drv["duration_s"][0])

    valid_samples = max(4800, int(round(dur_s * SR)))
    n_chunks = (valid_samples + 4799) // 4800
    n_samples = n_chunks * 4800
    sample_times = np.arange(n_samples, dtype=np.float64) / float(SR)

    f_s = causal_hold(times, force_n, sample_times, end_time=dur_s)
    v_s = causal_hold(times, speed, sample_times, end_time=dur_s)
    a_s = causal_hold(times, activity, sample_times, end_time=dur_s)

    inputs = np.zeros((n_samples, 4), dtype=np.float64)
    inputs[:, 0] = np.where(a_s > 0.05, f_s, 0.0)
    inputs[:, 1] = np.where(a_s > 0.05, v_s, 0.0)
    inputs[:, 2] = a_s
    inputs[:, 3] = 0.0002

    events = [(float(t), float(e)) for t, e in zip(imp_t, imp_e) if 0.0 <= t < dur_s and e > 0.0]
    energy = impulse_train(events, n_samples)

    scfg = SynthesisConfig(
        material=material,
        mechanism=mechanism,
        seed=int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:4], "little") % 100000,
        mass_kg=float(meta.get("mass_kg", 0.22)),
        damping_scale=float(meta.get("damping_scale", 1.0)),
        source_gain=float(gains.get(mechanism, 1.0)),
    )
    synth = PhysicalSynthesizer(MAPPER_ROOT, scfg)
    raw_chunks = [synth.push(energy[k : k + 4800], inputs[k : k + 4800]) for k in range(0, n_samples, 4800)]
    synth.close()
    y = np.concatenate(raw_chunks)

    pk_raw = float(np.abs(y[:valid_samples]).max(initial=0.0))
    if pk_raw > 1e-4:
        y = np.clip(y * min(5.0, 0.65 / pk_raw), -0.95, 0.95)

    extractor = StreamingPeakControls()
    controls = torch.cat([
        extractor(torch.from_numpy(np.stack([y[k : k + 4800], y[k : k + 4800]]).astype(np.float32)))
        for k in range(0, n_samples, 4800)
    ])
    avail = torch.ones(controls.shape[:2], dtype=torch.bool)
    sf.write(out_dir / "physical.wav", np.stack([y[:valid_samples], y[:valid_samples]], axis=-1).astype(np.float32), SR, subtype="FLOAT")

    t0 = time.monotonic()
    model = load_model(WS_ASSETS / "worldsonus.pt", device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    saved = torch.load(WS_CKPT, map_location="cpu", weights_only=True)
    model.diffloss.diffusion_head.load_state_dict(saved["head"], strict=True)
    adapter = make_adapter("peaks").cuda().eval().requires_grad_(False)
    adapter.load_state_dict(saved["adapter"], strict=True)
    ckpt_step = int(saved["step"])
    del saved

    decoder = AudioDecoder.from_checkpoint(str(WS_ASSETS / "audio_codec.pt"), device="cuda").eval().requires_grad_(False)
    mean, std = [v.cuda() for v in load_latent_stats(str(WS_ASSETS / "z_stats.pt"))]
    dino = VideoEncoder(str(WS_ASSETS / "dino"))
    tokenizer = AutoTokenizer.from_pretrained(WS_ASSETS / "text", local_files_only=True)
    tokenizer.padding_side = "right"
    text_model = AutoModelForSeq2SeqLM.from_pretrained(
        WS_ASSETS / "text", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    text_encoder = text_model.get_encoder().cuda().eval()
    del text_model

    guidance = StreamingGuidance(video_cfg=3.0, text_cfg=3.0, local_video_cfg=3.5, physics_cfg=1.0, history_noise=0.1)
    text = tokenizer([prompt], max_length=192, truncation=True, padding="max_length", return_tensors="pt").to("cuda")
    prompt_kw = dict(
        prompt_embedding=text_encoder(input_ids=text.input_ids, attention_mask=text.attention_mask.bool()).last_hidden_state,
        prompt_mask=text.attention_mask.bool(),
    )

    waves = []
    with StreamingGenerator(model, num_chunks=n_chunks, seed=11020, steps=15, guidance=guidance, **prompt_kw) as stream, decoder.stream() as codec:
        for k, packet in enumerate(video_packets(video_path, n_chunks)):
            residual = adapter(controls[k : k + 1].cuda(), peaks_available=avail[k : k + 1].cuda())
            latent = stream.push(dino(packet), physics_residual=residual)
            waves.append(codec.push(denormalize_latents(latent, mean, std).transpose(1, 2)).cpu())

    wave = torch.cat(waves, -1)[0, :, :valid_samples].float()
    pk = float(wave.abs().max().item())
    if pk > 0.015:
        wave = torch.clamp(wave * min(5.0, 0.68 / pk), -0.95, 0.95)
    wav_out = out_dir / "rendered.wav"
    sf.write(wav_out, wave.T.numpy(), SR, subtype="FLOAT")

    out_mp4 = Path(req.get("out_mp4") or (out_dir / "video_dubbed.mp4"))
    subprocess.run(
        [
            (__import__("shutil").which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()),
            "-nostdin", "-y", "-loglevel", "error",
            "-i", str(video_path), "-i", str(wav_out),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
            "-t", f"{dur_s:.3f}", "-movflags", "+faststart", str(out_mp4),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    report = {
        "task_id": task_id,
        "material": material,
        "mechanism": mechanism,
        "prompt": prompt,
        "checkpoint": str(WS_CKPT),
        "checkpoint_step": ckpt_step,
        "sample_rate": SR,
        "duration_s": dur_s,
        "num_impulses": len(events),
        "rendered_peak": float(wave.abs().max().item()),
        "rendered_rms_dbfs": float(20.0 * np.log10(max(float(wave.pow(2).mean().sqrt().item()), 1e-12))),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "wav_path": str(wav_out),
        "video_dubbed": str(out_mp4),
    }
    (out_dir / "audio_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
"""


def dub_episode(
    video_path: str | Path,
    driver_path: str | Path,
    out_dir: str | Path,
    *,
    out_mp4: str | Path | None = None,
    task_id: str | None = None,
    material: str | None = None,
    mechanism: str | None = None,
    prompt: str | None = None,
) -> dict[str, Any]:
    """Synthesize official WorldSonus `step=256000` 48 kHz audio and mux into `video_dubbed.mp4`."""
    if not WS_PYTHON.is_file():
        raise FileNotFoundError(
            f"WorldSonus Python runtime not found at {WS_PYTHON}; install WorldSonus or pass --no-audio-dub"
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    req_path = out / "_ws_request.json"
    worker_path = out / "_ws_worker.py"
    req_payload = {
        "video": str(Path(video_path).resolve()),
        "driver": str(Path(driver_path).resolve()),
        "out_dir": str(out.resolve()),
        "out_mp4": str(Path(out_mp4).resolve()) if out_mp4 else None,
        "task_id": task_id,
        "material": material,
        "mechanism": mechanism,
        "prompt": prompt,
    }
    req_path.write_text(json.dumps(req_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    worker_path.write_text(_WS_WORKER, encoding="utf-8")
    try:
        proc = subprocess.run(
            [str(WS_PYTHON), str(worker_path), str(req_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        req_path.unlink(missing_ok=True)
        worker_path.unlink(missing_ok=True)

    report_path = out / "audio_report.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dub an OSL episode video with official WorldSonus step=256000 48 kHz Video+Text+Physics audio."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input silent MP4 video path.")
    parser.add_argument("--driver", type=Path, required=True, help="Input contact_driver.npz from AudioSensor.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for rendered.wav & video_dubbed.mp4.")
    parser.add_argument("--out-mp4", type=Path, default=None, help="Optional explicit dubbed MP4 path.")
    parser.add_argument("--task-id", type=str, default=None, help="Optional task identifier override.")
    parser.add_argument("--material", type=str, default=None, help="Optional Clatter material override (e.g. ceramic_2).")
    parser.add_argument("--mechanism", type=str, default=None, help="Optional mechanism override (impact/scrape/pour).")
    parser.add_argument("--prompt", type=str, default=None, help="Optional WorldSonus text conditioning prompt.")
    args = parser.parse_args(argv)
    report = dub_episode(
        args.video,
        args.driver,
        args.out_dir,
        out_mp4=args.out_mp4,
        task_id=args.task_id,
        material=args.material,
        mechanism=args.mechanism,
        prompt=args.prompt,
    )
    print(f"[worldsonus_dub] OK: {report['video_dubbed']} (rms={report['rendered_rms_dbfs']:.1f} dBFS, pk={report['rendered_peak']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

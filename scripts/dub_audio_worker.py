"""Process stereo PBR pressure in the isolated WorldSonus environment."""

from __future__ import annotations
import json, os, subprocess, sys, time, shutil
from itertools import repeat
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

WS_ROOT = Path(sys.argv[1])
WS_ASSETS = WS_ROOT / "assets"
WS_CKPT = Path(os.environ.get(
    "WORLDSONUS_CKPT",
    WS_ROOT / "outputs/clean-object-training/peaks/final.pt"))
sys.path.insert(0, str(WS_ROOT))

from worldsonus.checkpoint import load_model
from worldsonus.codec import (
    AudioDecoder, denormalize_latents, load_latent_stats,
)
from worldsonus.control_experiment import make_adapter
from worldsonus.features import VideoEncoder, VideoFrames
from worldsonus.peak_controls import StreamingPeakControls
SR = 48000
from worldsonus.streaming import StreamingGenerator, StreamingGuidance


def video_packets(path, chunks):
    frames = VideoFrames(str(path), seconds=chunks / 10.0, long_edge=640)
    source = frames.batches(1)
    stream = _repeat_last(source)
    try:
        for _ in range(chunks):
            yield torch.cat([next(stream) for _ in range(3)])
    finally:
        source.close()


def _repeat_last(source):
    last = None
    try:
        for last in source:
            yield last
    except EOFError:
        pass
    yield from _padding(last)


def _padding(last):
    if last is None:
        raise RuntimeError("WorldSonus requires at least one video frame")
    yield from repeat(last)


def _pressure(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != SR or wave.shape[1] != 2:
        raise ValueError("PBR input must be 48 kHz stereo")
    return wave


def _controls(path):
    wave = _pressure(path)
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError("PBR input must contain finite pressure")
    valid_samples = len(wave)
    n_chunks = (valid_samples + 4799) // 4800
    padded = np.pad(wave, ((0, n_chunks * 4800 - valid_samples), (0, 0)))
    extractor = StreamingPeakControls()
    controls = torch.cat([
        extractor(torch.from_numpy(chunk.T.copy()))
        for chunk in np.split(padded, n_chunks)
    ])
    avail = torch.ones(controls.shape[:2], dtype=torch.bool)
    return controls, avail, valid_samples


@torch.inference_mode()
def run():
    req = json.load(sys.stdin)
    controls, avail, valid_samples = _controls(req["physical"])
    n_chunks = (valid_samples + 4799) // 4800
    video_path = Path(req["video"])
    prompt = req["prompt"] or "A robot manipulates objects on a table."
    t0 = time.monotonic()
    model = load_model(
        WS_ASSETS / "worldsonus.pt", device="cuda",
        dtype=torch.bfloat16).eval().requires_grad_(False)
    saved = torch.load(WS_CKPT, map_location="cpu", weights_only=True)
    model.diffloss.diffusion_head.load_state_dict(saved["head"], strict=True)
    adapter = make_adapter("peaks").cuda().eval().requires_grad_(False)
    adapter.load_state_dict(saved["adapter"], strict=True)
    ckpt_step = int(saved["step"])
    del saved

    decoder = AudioDecoder.from_checkpoint(
        str(WS_ASSETS / "audio_codec.pt"),
        device="cuda").eval().requires_grad_(False)
    stats = load_latent_stats(str(WS_ASSETS / "z_stats.pt"))
    mean, std = [v.cuda() for v in stats]
    dino = VideoEncoder(str(WS_ASSETS / "dino"))
    tokenizer = AutoTokenizer.from_pretrained(
        WS_ASSETS / "text", local_files_only=True)
    tokenizer.padding_side = "right"
    text_model = AutoModelForSeq2SeqLM.from_pretrained(
        WS_ASSETS / "text", local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa"
    )
    text_encoder = text_model.get_encoder().cuda().eval()
    del text_model

    guidance = StreamingGuidance(
        video_cfg=3.0, text_cfg=3.0, local_video_cfg=3.5,
        physics_cfg=1.0, history_noise=0.1)
    text = tokenizer(
        [prompt], max_length=192, truncation=True, padding="max_length",
        return_tensors="pt").to("cuda")
    prompt_kw = dict(
        prompt_embedding=text_encoder(
            input_ids=text.input_ids,
            attention_mask=text.attention_mask.bool()).last_hidden_state,
        prompt_mask=text.attention_mask.bool(),
    )

    waves = []
    generator = StreamingGenerator(
        model, num_chunks=n_chunks, seed=11020, steps=15,
        guidance=guidance, **prompt_kw)
    with generator as stream, decoder.stream() as codec:
        for k, packet in enumerate(video_packets(video_path, n_chunks)):
            residual = adapter(
                controls[k : k + 1].cuda(),
                peaks_available=avail[k : k + 1].cuda())
            latent = stream.push(dino(packet), physics_residual=residual)
            raw = denormalize_latents(latent, mean, std)
            waves.append(codec.push(raw.transpose(1, 2)).cpu())

    wave = torch.cat(waves, -1)[0, :, :valid_samples].float()
    _save(req, wave, prompt, t0, ckpt_step)


def _save(req, wave, prompt, t0, ckpt_step):
    out_dir = Path(req["out_dir"])
    dur_s = wave.shape[-1] / SR
    pk = float(wave.abs().max().item())
    if pk > 0.015:
        wave = torch.clamp(wave * min(5.0, 0.68 / pk), -0.95, 0.95)
    wav_out = out_dir / "worldsonus.wav"
    sf.write(wav_out, wave.T.numpy(), SR, subtype="FLOAT")

    out_mp4 = Path(req.get("out_mp4") or (out_dir / "video_dubbed.mp4"))
    subprocess.run(
        [
            (shutil.which("ffmpeg")
             or __import__("imageio_ffmpeg").get_ffmpeg_exe()),
            "-nostdin", "-y", "-loglevel", "error",
            "-i", req["video"], "-i", str(wav_out),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
            "-t", f"{dur_s:.3f}", "-movflags", "+faststart", str(out_mp4),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    rms = float(wave.pow(2).mean().sqrt().item())
    report = {
        "task_id": req["task_id"],
        "prompt": prompt,
        "checkpoint": str(WS_CKPT),
        "checkpoint_step": ckpt_step,
        "sample_rate": SR,
        "duration_s": dur_s,
        "physical": req["physical"],
        "rendered_peak": float(wave.abs().max().item()),
        "rendered_rms_dbfs": float(20.0 * np.log10(max(rms, 1e-12))),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "wav_path": str(wav_out),
        "video_dubbed": str(out_mp4),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (out_dir / "audio_report.json").write_text(text, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()

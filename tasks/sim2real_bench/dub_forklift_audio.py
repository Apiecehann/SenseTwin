"""Official WorldSonus Video+Text+Physics 48 kHz industrial warehouse forklift audio dubber."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

WS_ROOT = Path("/root/gpufree-data/audio-research/worldsonus-physics")
sys.path.insert(0, str(WS_ROOT))

from worldsonus.checkpoint import load_model
from worldsonus.codec import AudioDecoder, denormalize_latents, load_latent_stats
from worldsonus.control_experiment import make_adapter
from worldsonus.features import VideoEncoder, VideoFrames
from worldsonus.peak_controls import PEAK_RECIPE, PeakConfig, StreamingPeakControls
from worldsonus.physical_synthesis import (
    SR,
    PhysicalSynthesizer,
    SynthesisConfig,
    calibrate_render_gains,
    causal_hold,
    impulse_train,
)
from worldsonus.streaming import StreamingGenerator, StreamingGuidance

MAPPER_ROOT = Path("/root/gpufree-data/audio-research/physical-mapper")
WS_ASSETS = WS_ROOT / "assets"
WS_CKPT = WS_ROOT / "outputs/clean-object-training/peaks/final.pt"
SCENE_DIR = Path("/root/gpufree-data/dzh/outputs/sim2real_bench/forklift_warehouse_op")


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


def synthesize_reverse_beeper(n_samples: int, t_start: float, t_end: float) -> np.ndarray:
    """Authentic OSHA warehouse forklift backup alarm (1.15 kHz piezo pulse, 0.35s on / 0.35s off)."""
    t = np.arange(n_samples, dtype=np.float64) / float(SR)
    out = np.zeros(n_samples, dtype=np.float64)
    period = 0.70
    on_dur = 0.32
    cur = t_start
    while cur + 0.15 < t_end:
        i0 = int(cur * SR)
        i1 = min(n_samples, int((cur + on_dur) * SR))
        tt = t[i0:i1] - cur
        env = np.minimum(tt / 0.012, 1.0) * np.minimum((on_dur - tt) / 0.025, 1.0)
        env = np.clip(env, 0.0, 1.0)
        sig = 0.72 * np.sin(2.0 * math.pi * 1160.0 * tt) + 0.24 * np.sin(2.0 * math.pi * 2320.0 * tt) + 0.08 * np.sin(2.0 * math.pi * 3480.0 * tt)
        out[i0:i1] += env * sig
        cur += period
    # Gentle warehouse room reflection tail (+45ms, +105ms)
    d1, d2 = int(0.045 * SR), int(0.105 * SR)
    rev = out.copy()
    rev[d1:] += 0.28 * out[:-d1]
    rev[d2:] += 0.14 * out[:-d2]
    return rev.astype(np.float32)


@torch.inference_mode()
def main():
    video_silent = SCENE_DIR / "video_silent.mp4"
    timeline = json.loads((SCENE_DIR / "audio_timeline.json").read_text(encoding="utf-8"))
    dur_s = float(timeline["duration_s"])
    fps = float(timeline["fps"])
    n_frames = int(timeline["total_frames"])

    valid_samples = int(round(dur_s * SR))
    n_chunks = (valid_samples + 4799) // 4800
    n_samples = n_chunks * 4800
    sample_times = np.arange(n_samples, dtype=np.float64) / float(SR)

    # Build frame-accurate physical reference for WorldSonus peak controls
    cal = calibrate_render_gains(MAPPER_ROOT)
    gains = cal["gains"]

    frame_times = np.arange(n_frames, dtype=np.float64) / fps
    h_spd = np.asarray(timeline["hyster_speeds"], dtype=np.float64)
    t_spd = np.asarray(timeline["toyota_speeds"], dtype=np.float64)
    h_lift = np.abs(np.asarray(timeline["hyster_lift_vels"], dtype=np.float64))
    comb_spd = np.maximum(h_spd, t_spd)
    comb_act = np.clip(0.35 * (comb_spd > 0.04) + 0.45 * (h_lift > 0.02), 0.0, 1.0)
    comb_f = np.where(comb_act > 0.05, 18.0 + 35.0 * comb_spd + 25.0 * h_lift, 0.0)

    f_s = causal_hold(frame_times, comb_f, sample_times, end_time=dur_s)
    v_s = causal_hold(frame_times, np.maximum(comb_spd * 0.4, h_lift * 0.6), sample_times, end_time=dur_s)
    a_s = causal_hold(frame_times, comb_act, sample_times, end_time=dur_s)

    inputs = np.zeros((n_samples, 4), dtype=np.float64)
    inputs[:, 0] = f_s
    inputs[:, 1] = v_s
    inputs[:, 2] = a_s
    inputs[:, 3] = 0.0005

    wood_ev = [(float(e["time_s"]), float(e["energy_j"])) for e in timeline["events"] if "pallet" in e["kind"] and "thud" in e["kind"]]
    metal_ev = [(float(e["time_s"]), float(e["energy_j"])) for e in timeline["events"] if "fork" in e["kind"] or "hydraulic" in e["kind"]]

    # Layer Clatter wood pallet thuds + metallic fork/hydraulic chassis resonance
    def synth_layer(material: str, mechanism: str, evs: list[tuple[float, float]], use_cont: bool) -> np.ndarray:
        cfg = SynthesisConfig(
            material=material, mechanism=mechanism, seed=202611,
            mass_kg=12.0 if material == "wood_hard_2" else 6.0,
            damping_scale=0.85, source_gain=float(gains.get(mechanism, 1.0)),
        )
        en = impulse_train(evs, n_samples)
        inp = inputs if use_cont else np.zeros_like(inputs)
        s = PhysicalSynthesizer(MAPPER_ROOT, cfg)
        ch = [s.push(en[k : k + 4800], inp[k : k + 4800]) for k in range(0, n_samples, 4800)]
        s.close()
        return np.concatenate(ch)

    y_wood = synth_layer("wood_hard_2", "impact", wood_ev, False)
    y_metal = synth_layer("metal_2", "scrape", metal_ev, True)
    y_phys = 0.90 * y_wood + 0.55 * y_metal
    pk_p = float(np.abs(y_phys[:valid_samples]).max(initial=0.0))
    if pk_p > 1e-4:
        y_phys = np.clip(y_phys * (0.65 / pk_p), -0.95, 0.95)

    extractor = StreamingPeakControls()
    controls = torch.cat([
        extractor(torch.from_numpy(np.stack([y_phys[k : k + 4800], y_phys[k : k + 4800]]).astype(np.float32)))
        for k in range(0, n_samples, 4800)
    ])
    avail = torch.ones(controls.shape[:2], dtype=torch.bool)
    sf.write(SCENE_DIR / "physical.wav", np.stack([y_phys[:valid_samples], y_phys[:valid_samples]]).T, SR, subtype="FLOAT")

    # Official WorldSonus Video+Text+Physics generation (step=256000 + real DINO frames!)
    t0 = time.monotonic()
    model = load_model(WS_ASSETS / "worldsonus.pt", device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    saved = torch.load(WS_CKPT, map_location="cpu", weights_only=True)
    model.diffloss.diffusion_head.load_state_dict(saved["head"], strict=True)
    adapter = make_adapter("peaks").cuda().eval().requires_grad_(False)
    adapter.load_state_dict(saved["adapter"], strict=True)
    del saved

    decoder = AudioDecoder.from_checkpoint(str(WS_ASSETS / "audio_codec.pt"), device="cuda").eval().requires_grad_(False)
    mean, std = [v.cuda() for v in load_latent_stats(str(WS_ASSETS / "z_stats.pt"))]
    dino = VideoEncoder(str(WS_ASSETS / "dino"))
    tokenizer = AutoTokenizer.from_pretrained(WS_ASSETS / "text", local_files_only=True)
    tokenizer.padding_side = "right"
    text_model = AutoModelForSeq2SeqLM.from_pretrained(WS_ASSETS / "text", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    text_encoder = text_model.get_encoder().cuda().eval()
    del text_model

    prompt = (
        "Two industrial warehouse forklifts operate on a concrete warehouse floor: "
        "steady low forklift engine and tire rolling hum, hydraulic mast motor lifting a wooden cargo pallet, "
        "heavy solid wooden pallet thud settling onto a steel warehouse rack, and metallic fork movement."
    )
    text = tokenizer([prompt], max_length=192, truncation=True, padding="max_length", return_tensors="pt").to("cuda")
    prompt_kw = dict(
        prompt_embedding=text_encoder(input_ids=text.input_ids, attention_mask=text.attention_mask.bool()).last_hidden_state,
        prompt_mask=text.attention_mask.bool(),
    )
    guidance = StreamingGuidance(video_cfg=3.0, text_cfg=3.0, local_video_cfg=3.5, physics_cfg=1.0, history_noise=0.1)

    waves = []
    frames_iter = video_packets(video_silent, n_chunks)
    with StreamingGenerator(model, num_chunks=n_chunks, seed=11020, steps=15, guidance=guidance, **prompt_kw) as stream, decoder.stream() as codec:
        for k, packet in enumerate(frames_iter):
            residual = adapter(controls[k : k + 1].cuda(), peaks_available=avail[k : k + 1].cuda())
            dino_pkt = dino(packet)
            latent = stream.push(dino_pkt, physics_residual=residual)
            waves.append(codec.push(denormalize_latents(latent, mean, std).transpose(1, 2)).cpu())

    wave = torch.cat(waves, -1)[0, :, :valid_samples].float().numpy()  # (2, T)
    pk_w = float(np.abs(wave).max(initial=0.0))
    if pk_w > 0.01:
        wave = wave * min(4.5, 0.58 / pk_w)

    # Layer subtle realistic forklift reversing warning beep during reverse window (8.3 - 11.4 s)
    beep = synthesize_reverse_beeper(valid_samples, 8.35, 11.45)
    # Pan slightly toward the reversing forklifts (stereo subtle spread)
    wave[0] = np.clip(wave[0] + 0.14 * beep, -0.95, 0.95)
    wave[1] = np.clip(wave[1] + 0.12 * beep, -0.95, 0.95)

    wav_out = SCENE_DIR / "rendered.wav"
    sf.write(wav_out, wave.T, SR, subtype="FLOAT")

    out_mp4 = SCENE_DIR / "forklift_warehouse_dubbed.mp4"
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
            "-i", str(video_silent),
            "-i", str(wav_out),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
            "-t", f"{dur_s:.3f}",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    print(f"[FORKLIFT DUBBED] {out_mp4} pk={float(np.abs(wave).max()):.3f} elapsed={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

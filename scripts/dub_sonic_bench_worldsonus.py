#!/usr/bin/env python3
"""Full 364-Clip WorldSonus (peaks/final.pt, 19-ch Bands+Peaks) Batch Inference on L40 GPU.

Reads finalized lossless 48 kHz Pure-Physics WAVs from `all364_v80_clean` (or a race-free snapshot),
extracts 19-ch causal Bands+Peaks controls via `worldsonus.peak_controls`, runs WorldSonus streaming
inference on L40 GPU, muxes 48 kHz AAC MP4s into sibling directory `all364_v80_worldsonus/`, and
writes per-slot atomic metadata with input WAV SHA-256 provenance.

Verified non-contact silent clips (digital silence physics WAVs) remain strictly silent without
hallucinating phantom audio.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = Path(
    os.environ.get("SENSETWIN_SONIC_BENCH_ROOT")
    or os.environ.get("SENSETWIN_SONIC_BASE")
    or str(REPO_ROOT / "outputs" / "sonic_bench")
)
GAL_ROOT = Path(os.environ.get("SENSETWIN_SONIC_GALLERY", str(BASE)))
WS_ROOT = Path(os.environ.get("WORLDSONUS_ROOT", str(REPO_ROOT / "third-party" / "worldsonus-physics")))
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from worldsonus.checkpoint import load_model
from worldsonus.codec import AudioDecoder, denormalize_latents, load_latent_stats
from worldsonus.control_experiment import make_adapter
from worldsonus.features import VideoEncoder, VideoFrames
from worldsonus.peak_controls import PEAK_RECIPE, PeakConfig, peak_controls
from worldsonus.streaming import StreamingGenerator, StreamingGuidance

SR = 48000


def video_packets(path: Path, chunks: int):
    """Exact match to worldsonus/scripts/generate_omnisense_audio.py & v71 pilot."""
    source = VideoFrames(path, seconds=chunks / 10, long_edge=640).batches(1)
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
                            raise ValueError(f"Video yielded no frames: {path}")
                frames.append(last)
            yield torch.cat(frames)
    finally:
        source.close()


def mux_mp4_atomic(src_vid: Path, wav_path: Path, out_mp4: Path, dur_s: float) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp4.parent / f".{out_mp4.stem}.{os.getpid()}.tmp.mp4"
    try:
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y",
                "-i", str(src_vid), "-i", str(wav_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
                "-t", f"{dur_s:.6f}", "-movflags", "+faststart",
                str(tmp),
            ],
            check=True,
            stdin=subprocess.DEVNULL,
        )
        tmp.replace(out_mp4)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def quick_stats(wav: np.ndarray, sr: int = SR) -> dict[str, Any]:
    mono = wav.mean(axis=0) if wav.ndim == 2 else wav
    mono = np.asarray(mono, dtype=np.float64)
    pk = float(np.max(np.abs(mono))) if len(mono) else 0.0
    rms = float(np.sqrt(np.mean(mono ** 2))) if len(mono) else 0.0
    rms_db = 20.0 * math.log10(max(rms, 1e-12)) if pk > 0 else -120.0
    hop = sr // 50
    if len(mono) >= hop and pk > 0:
        rf = np.array([math.sqrt(float(np.mean(mono[k:k + hop] ** 2))) for k in range(0, len(mono) - hop + 1, hop)])
        act = rf[rf > 10 ** (-65.0 / 20.0)]
        act_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(act ** 2))), 1e-12)) if len(act) else rms_db
    else:
        act_db = -120.0
    if pk > 0 and len(mono) > 1:
        S = np.abs(np.fft.rfft(mono)) ** 2
        f = np.fft.rfftfreq(len(mono), 1.0 / sr)
        tot = max(float(S.sum()), 1e-30)
        cent = float(np.sum(f * S) / tot)
        hi2k = float(S[f >= 2000.0].sum()) / tot * 100.0
    else:
        cent, hi2k = 0.0, 0.0
    return {
        "rms_dbfs": round(rms_db, 2),
        "active_rms_dbfs": round(act_db, 2),
        "peak": round(pk, 4),
        "centroid_hz": round(cent, 1),
        "hi2k_pct": round(hi2k, 1),
    }


@torch.inference_mode()
def run_stream_worldsonus(
    model,
    decoder,
    mean,
    std,
    dino_feats: list[torch.Tensor],
    prompt_dict: dict[str, torch.Tensor],
    valid_samples: int,
    adapter,
    controls: torch.Tensor,
    peaks_available: torch.Tensor,
    seed: int = 11020,
    steps: int = 15,
) -> np.ndarray:
    chunks = len(dino_feats)
    guidance = StreamingGuidance(video_cfg=3.0, text_cfg=3.0, local_video_cfg=8.0)
    waves = []
    with StreamingGenerator(model, num_chunks=chunks, seed=seed, steps=steps, guidance=guidance, **prompt_dict) as stream, decoder.stream() as codec:
        for k in range(chunks):
            residual = adapter(controls[k:k + 1].cuda(), peaks_available=peaks_available[k:k + 1].cuda())
            latent = stream.push(dino_feats[k].cuda(), physics_residual=residual)
            waves.append(codec.push(denormalize_latents(latent, mean, std).transpose(1, 2)).cpu())
    wave = torch.cat(waves, -1)[0, :, :valid_samples].float().numpy()
    if wave.shape != (2, valid_samples) or not np.isfinite(wave).all():
        raise RuntimeError(f"Invalid waveform shape/values: {wave.shape}")
    return wave


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys-dir", type=Path, default=GAL_ROOT / "all364_v80_clean")
    ap.add_argument("--out-dir", type=Path, default=GAL_ROOT / "all364_v80_worldsonus")
    ap.add_argument("--pillars", type=str, default="P1,P2,P3,P4,P5,P6,P7")
    ap.add_argument("--seed", type=int, default=11020)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=40, help="Pre-extract DINO/text per batch to bound RAM/VRAM")
    args = ap.parse_args()

    t_all = time.time()
    pillars = {p.strip() for p in args.pillars.split(",") if p.strip()}
    out_dir: Path = args.out_dir
    wav_dir = out_dir / "ws_wavs"
    mp4_dir = out_dir / "ws_videos"
    meta_dir = out_dir / "slot_meta"
    for d in (out_dir, wav_dir, mp4_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    av_man = json.loads((GAL_ROOT / "manifest_364_av.json").read_text(encoding="utf-8"))
    prompt_by_sk = {s["slot_key"]: str(s.get("base_prompt") or "") for s in av_man["slots"]}

    phys_man = json.loads((args.phys_dir / "v53_full_364_manifest.json").read_text(encoding="utf-8"))
    slots = [s for s in phys_man["slots"] if s["family"] in pillars]
    print(f"[WorldSonus v8.0] Target pillars={sorted(pillars)} slots={len(slots)} out={out_dir}", flush=True)

    # Filter slots that already have a valid completed MP4 + WAV matching current input WAV SHA-256
    todo: list[dict[str, Any]] = []
    skipped_done = 0
    for s in slots:
        sk = s["slot_key"]
        in_wav = args.phys_dir / "final_wavs" / f"{sk}.wav"
        if not in_wav.is_file():
            raise FileNotFoundError(f"Missing physics WAV: {in_wav}")
        in_sha = hashlib.sha256(in_wav.read_bytes()).hexdigest()
        mpath = meta_dir / f"{sk}.json"
        wpath = wav_dir / f"{sk}.wav"
        vpath = mp4_dir / f"{sk}.mp4"
        if mpath.is_file() and wpath.is_file() and vpath.is_file() and vpath.stat().st_size > 1024:
            try:
                old_m = json.loads(mpath.read_text(encoding="utf-8"))
                if old_m.get("input_wav_sha256") == in_sha:
                    skipped_done += 1
                    continue
            except Exception:
                pass
        s_copy = dict(s)
        s_copy["_in_wav"] = in_wav
        s_copy["_in_sha"] = in_sha
        s_copy["_prompt"] = prompt_by_sk.get(sk, "")
        todo.append(s_copy)

    print(f"  Already completed & SHA-verified: {skipped_done} | Remaining to run: {len(todo)}", flush=True)
    if not todo:
        print("  Nothing to run; rebuilding combined manifest.", flush=True)
        rebuild_manifest(out_dir, phys_man)
        return

    # 1. Handle verified non-contact / digital silence slots immediately (zero hallucination!)
    active_todo: list[dict[str, Any]] = []
    for s in todo:
        sk = s["slot_key"]
        dur_s = float(s["duration_s"])
        valid_samples = round(dur_s * SR)
        y_in, sr_in = sf.read(s["_in_wav"], dtype="float32")
        assert sr_in == SR, f"Unexpected SR {sr_in} for {sk}"
        y_mono = y_in.mean(axis=1) if y_in.ndim == 2 else y_in
        if len(y_mono) < valid_samples:
            y_mono = np.pad(y_mono, (0, valid_samples - len(y_mono)))
        else:
            y_mono = y_mono[:valid_samples]
        is_silent = bool(s.get("verified_non_contact")) or float(np.max(np.abs(y_mono))) < 1e-7
        if is_silent:
            zero_stereo = np.zeros((2, valid_samples), dtype=np.float32)
            wpath = wav_dir / f"{sk}.wav"
            vpath = mp4_dir / f"{sk}.mp4"
            sf.write(wpath, zero_stereo.T, SR, subtype="PCM_16")
            mux_mp4_atomic(Path(s["src_vid"]), wpath, vpath, dur_s)
            rec = {
                "slot_key": sk,
                "id": s["id"],
                "family": s["family"],
                "variant": s["variant"],
                "title_zh": s.get("title_zh", ""),
                "variant_desc": s.get("variant_desc", ""),
                "prompt": s["_prompt"],
                "mechanism": s.get("mechanism", ""),
                "duration_s": dur_s,
                "verified_non_contact": True,
                "skipped_non_contact": True,
                "input_wav_sha256": s["_in_sha"],
                "peak_valid_frac": 0.0,
                "phys_stats": s["v53_phys_stats"],
                "ws_stats": quick_stats(zero_stereo, SR),
                "elapsed_s": 0.0,
            }
            (meta_dir / f"{sk}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [SILENT  ] {sk:28s} verified_non_contact -> digital silence preserved", flush=True)
            continue

        chunks = (valid_samples + 4799) // 4800
        pad_n = chunks * 4800 - valid_samples
        y_pad = np.pad(y_mono, (0, pad_n)) if pad_n > 0 else y_mono
        stereo_t = torch.from_numpy(np.stack([y_pad, y_pad], axis=0)).float().contiguous()
        ctrls = peak_controls(stereo_t, PeakConfig())
        assert ctrls.shape == (chunks, 12, 19) and torch.isfinite(ctrls).all()
        peak_valid_frac = float(ctrls[..., 10:].reshape(-1, 3, 3)[..., 2].mean().item())
        s["_valid_samples"] = valid_samples
        s["_chunks"] = chunks
        s["_controls"] = ctrls
        s["_peak_valid_frac"] = round(peak_valid_frac, 4)
        active_todo.append(s)

    print(f"  Active clips for WorldSonus GPU inference: {len(active_todo)}", flush=True)
    if not active_todo:
        rebuild_manifest(out_dir, phys_man)
        return

    # 2. Load DINOv3 + T5Gemma 2 ONCE, pre-extract all active clip features to CPU RAM (979 GB RAM!)
    assets = WS_ROOT / "assets"
    print(f"\n[Stage 1] Loading DINOv3 & T5Gemma 2 on L40 GPU to extract {len(active_todo)} clips...", flush=True)
    t_enc = time.time()
    dino = VideoEncoder(str(assets / "dino"))
    tokenizer = AutoTokenizer.from_pretrained(assets / "text", local_files_only=True)
    tokenizer.padding_side = "right"
    text_model = AutoModelForSeq2SeqLM.from_pretrained(
        assets / "text", local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    text_encoder = text_model.get_encoder().cuda().eval()
    del text_model

    dino_cache: dict[str, list[torch.Tensor]] = {}
    prompt_cache: dict[str, dict[str, torch.Tensor]] = {}
    for idx, s in enumerate(active_todo, 1):
        sk = s["slot_key"]
        chunks = s["_chunks"]
        dino_cache[sk] = [dino(pkt).cpu() for pkt in video_packets(Path(s["src_vid"]), chunks)]
        toks = tokenizer([s["_prompt"]], max_length=192, truncation=True, padding="max_length", return_tensors="pt").to("cuda")
        prompt_cache[sk] = {
            "prompt_embedding": text_encoder(input_ids=toks.input_ids, attention_mask=toks.attention_mask.bool()).last_hidden_state.cpu(),
            "prompt_mask": toks.attention_mask.bool().cpu(),
        }
        if idx % 25 == 0 or idx == len(active_todo):
            print(f"  [Encoders] {idx}/{len(active_todo)} clips extracted ({time.time() - t_enc:.1f}s)", flush=True)

    del dino, text_encoder, tokenizer
    torch.cuda.empty_cache()

    # 3. Load WorldSonus + peaks/final.pt + AudioDecoder ONCE and run all active clips
    print(f"\n[Stage 2] Loading WorldSonus + peaks/final.pt on L40 GPU...", flush=True)
    ckpt_path = WS_ROOT / "outputs/expanded-training/peaks/final.pt"
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert saved["mode"] == "peaks" and saved["recipe"] == PEAK_RECIPE and saved["peak_config"] == asdict(PeakConfig())
    ckpt_step = int(saved["step"])

    model = load_model(assets / "worldsonus.pt", device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    model.diffloss.diffusion_head.load_state_dict(saved["head"], strict=True)
    adapter = make_adapter("peaks").cuda().eval().requires_grad_(False)
    adapter.load_state_dict(saved["adapter"], strict=True)
    del saved

    decoder = AudioDecoder.from_checkpoint(str(assets / "audio_codec.pt"), device="cuda").requires_grad_(False)
    mean, std = [v.cuda() for v in load_latent_stats(str(assets / "z_stats.pt"))]

    t_gen = time.time()
    for idx, s in enumerate(active_todo, 1):
        sk = s["slot_key"]
        dur_s = float(s["duration_s"])
        ctrls = s["_controls"]
        avail_true = torch.ones(ctrls.shape[:2], dtype=torch.bool)
        pdict_gpu = {k: v.cuda() for k, v in prompt_cache[sk].items()}
        t0 = time.time()
        wave_ws = run_stream_worldsonus(
            model, decoder, mean, std, dino_cache[sk], pdict_gpu,
            s["_valid_samples"], adapter=adapter, controls=ctrls, peaks_available=avail_true,
            seed=args.seed, steps=args.steps,
        )
        dt = time.time() - t0
        # Gentle headroom safety only if neural decode ever spikes above 0.98
        raw_pk = float(np.max(np.abs(wave_ws)))
        if raw_pk > 0.98:
            wave_ws = (wave_ws * (0.98 / raw_pk)).astype(np.float32)

        wpath = wav_dir / f"{sk}.wav"
        vpath = mp4_dir / f"{sk}.mp4"
        sf.write(wpath, wave_ws.T, SR, subtype="PCM_16")
        mux_mp4_atomic(Path(s["src_vid"]), wpath, vpath, dur_s)
        st_ws = quick_stats(wave_ws, SR)

        rec = {
            "slot_key": sk,
            "id": s["id"],
            "family": s["family"],
            "variant": s["variant"],
            "title_zh": s.get("title_zh", ""),
            "variant_desc": s.get("variant_desc", ""),
            "prompt": s["_prompt"],
            "mechanism": s.get("mechanism", ""),
            "duration_s": dur_s,
            "verified_non_contact": False,
            "skipped_non_contact": False,
            "checkpoint_step": ckpt_step,
            "input_wav_sha256": s["_in_sha"],
            "peak_valid_frac": s["_peak_valid_frac"],
            "phys_stats": s["v53_phys_stats"],
            "ws_stats": st_ws,
            "raw_peak": round(raw_pk, 4),
            "elapsed_s": round(dt, 2),
        }
        (meta_dir / f"{sk}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        if idx <= 5 or idx % 10 == 0 or idx == len(active_todo):
            eta_m = (time.time() - t_gen) / idx * (len(active_todo) - idx) / 60.0
            print(
                f"  [WS {idx:3d}/{len(active_todo)}] {sk:28s} {dt:4.1f}s act={st_ws['active_rms_dbfs']:6.1f}dB "
                f"pk={st_ws['peak']:.3f} cent={st_ws['centroid_hz']:5.0f}Hz | ETA {eta_m:.1f}m",
                flush=True,
            )
        # Free per-clip cached tensors promptly
        dino_cache.pop(sk, None)
        prompt_cache.pop(sk, None)

    rebuild_manifest(out_dir, phys_man)
    print(f"\nDONE pillars={sorted(pillars)} in {(time.time() - t_all)/60.0:.1f} min -> {out_dir}", flush=True)


def rebuild_manifest(out_dir: Path, phys_man: dict[str, Any]) -> None:
    meta_dir = out_dir / "slot_meta"
    records = []
    for s in phys_man["slots"]:
        mp = meta_dir / f"{s['slot_key']}.json"
        if mp.is_file():
            records.append(json.loads(mp.read_text(encoding="utf-8")))
    (out_dir / "worldsonus_v80_manifest.json").write_text(
        json.dumps({"total_completed": len(records), "slots": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

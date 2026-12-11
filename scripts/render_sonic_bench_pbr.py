#!/usr/bin/env python3
"""Full 364-Slot (91 Tasks x 4 Variants) PBR Acoustic Engine Batch Renderer & Interactive Gallery Builder."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import html as html_mod
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import zlib

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import soundfile as sf

ENGINE_REVISION = "v8.0-clean"
REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("SENSETWIN_SONIC_BENCH_ROOT", str(REPO_ROOT / "data" / "sonic_bench")))
ENGINE_ROOT = REPO_ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine"
V5_ROOT = REPO_ROOT
OS_BENCH = BASE / "open-source-audio-bench"
MAPPER_ROOT = BASE / "wave-a-work" / "repo"
RUNTIME_ROOT = BASE / "runtime"
CAN_ROOT = BASE / "channel-release" / "verified-simulation"
RES_CAN_PATH = BASE / "channel-release-v2" / "resources.json"
ST_ROOT = BASE / "wave-b-osl" / "wave_c_release_staging"
RES_WC_PATH = ST_ROOT / "resources.used.json"
MAN_WC_PATH = ST_ROOT / "manifests" / "wave_c_release_65.json"

GAL33_DIR = BASE / "omnisense-364-v33-av-gallery"
OV_WE = GAL33_DIR / "wave_e_overlay"
RES_WE_PATH = OV_WE / "resources.wave_e.json"
MAN_WE_PATH = OV_WE / "wave_e_16_manifest.json"

OUT_DIR = GAL33_DIR / "v53_full_364"
FINAL_VID_DIR = OUT_DIR / "final_videos"
FINAL_WAV_DIR = OUT_DIR / "final_wavs"
PHYS_VID_DIR = OUT_DIR / "phys_videos"
PHYS_WAV_DIR = OUT_DIR / "phys_wavs"
SUPP_VID_DIR = OUT_DIR / "supp_videos"
SUPP_WAV_DIR = OUT_DIR / "supp_wavs"
SR = 48000

PILOT_26_SLOTS: set[str] = {
    "P1/02_chime:A", "P1/02_chime:C", "P1/03_box_lid:A", "P1/03_box_lid:D",
    "P1/08_collide:A", "P1/10_sphere_collision:A",
    "P2/01_slide:A", "P2/03_groove:A", "P2/08_spatula_scrape:A", "P2/11_roll:A",
    "P2/12_roll_ramp:A", "P2/18_disc_spin:A", "P2/20_hinge:A",
    "P3/06_tight_plug:A", "P3/07_cork_stopper:A",
    "P4/01_sheet_rub:A", "P4/17_roller_flatten:A",
    "P5/03_tear:A", "P5/08_slice_board_sweep:A",
    "P6/05_slosh:A", "P6/06_stir:A", "P6/09_liquid_lift:D", "P6/11_shake_pour_place:A",
    "P7/04_beads_water:A", "P7/06_shake_pour_place:A", "P7/10_granular_scoop:A",
}

REQUIRED_SDT_OBJECTS = ("SDTCommon.o", "SDTLiquids.o", "SDTResonators.o", "SDTInteractors.o")
REQUIRED_NATIVE_EXPORTS = (
    "sdt_pbr_render_fluid_stir",
    "sdt_pbr_render_lugre_friction",
    "sdt_pbr_render_principled_impacts",
    "sdt_pbr_render_principled_impacts_quad",
    "sdt_pbr_render_principled_impacts_quad_listener",
)


def verify_zero_cheating_invariants(engine_dir: Path | None = None) -> None:
    """Reject task-ID literals (including suffixed spellings like P1/01_tap) and AST variant-letter branches."""
    target_dir = Path(engine_dir) if engine_dir is not None else ENGINE_ROOT
    tid_re = re.compile(r"(?<![A-Za-z0-9_])P[1-7][_/][0-9]{2}(?![0-9])")
    var_re = re.compile(r"^[A-D]$")
    for py in sorted(target_dir.rglob("*.py")):
        txt = py.read_text(encoding="utf-8")
        m1 = tid_re.findall(txt)
        if m1:
            raise AssertionError(f"Forbidden task-ID literal in {py.name}: {m1}")
        tree = ast.parse(txt, filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert, ast.comprehension)):
                tests = node.ifs if isinstance(node, ast.comprehension) else [node.test]
                for test in tests:
                    for sub in ast.walk(test):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and var_re.fullmatch(sub.value):
                            raise AssertionError(
                                f"Forbidden variant-letter branch in {py.name}:{getattr(sub, 'lineno', '?')}: {sub.value!r}"
                            )
            elif isinstance(node, ast.Compare):
                # Also catch indirect assignments like `matched = (variant == "A"); if matched:`.
                names_in_cmp = {
                    sub.id.lower() for sub in ast.walk(node) if isinstance(sub, ast.Name)
                }
                attrs_in_cmp = {
                    sub.attr.lower() for sub in ast.walk(node) if isinstance(sub, ast.Attribute)
                }
                if any("variant" in tok for tok in names_in_cmp | attrs_in_cmp):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and var_re.fullmatch(sub.value):
                            raise AssertionError(
                                f"Forbidden variant-letter comparison in {py.name}:{getattr(sub, 'lineno', '?')}: {sub.value!r}"
                            )
            elif isinstance(node, ast.MatchValue) and isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, str) and var_re.fullmatch(node.value.value):
                    raise AssertionError(
                        f"Forbidden variant-letter match in {py.name}:{getattr(node, 'lineno', '?')}: {node.value.value!r}"
                    )
    print(f"[INVARIANT PASS] Zero task-IDs & zero variant-letter AST branches across {target_dir}/*.py", flush=True)


def validate_release_manifest(slots: list[dict[str, Any]]) -> None:
    """Enforce complete 91-scene x 4-variant (364 unique slot) release inventory before dispatch."""
    if len(slots) != 364:
        raise ValueError(f"Expected 364 release slots (91x4), got {len(slots)}")
    seen_keys: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    variants_by_scene: dict[str, set[str]] = {}
    for idx, s in enumerate(slots):
        sk = str(s.get("slot_key") or "").strip()
        tid = str(s.get("id") or "").strip()
        var = str(s.get("variant") or "").strip()
        if not sk or not tid or var not in {"A", "B", "C", "D"}:
            raise ValueError(f"Invalid slot record at index {idx}: slot_key={sk!r}, id={tid!r}, variant={var!r}")
        if sk in seen_keys:
            raise ValueError(f"Duplicate slot_key in release manifest: {sk!r}")
        if (tid, var) in seen_pairs:
            raise ValueError(f"Duplicate (id, variant) in release manifest: {(tid, var)!r}")
        seen_keys.add(sk)
        seen_pairs.add((tid, var))
        variants_by_scene.setdefault(tid, set()).add(var)
    if len(variants_by_scene) != 91:
        raise ValueError(f"Expected 91 unique scenes, got {len(variants_by_scene)}")
    bad_scenes = {tid: sorted(vs) for tid, vs in variants_by_scene.items() if vs != {"A", "B", "C", "D"}}
    if bad_scenes:
        raise ValueError(f"Incomplete A-D variant coverage in manifest: {bad_scenes}")


def build_sdt_pbr_so(os_bench_root: Path | None = None, repo_root: Path | None = None) -> Path:
    root = Path(repo_root) if repo_root is not None else V5_ROOT
    bench = Path(os_bench_root) if os_bench_root is not None else OS_BENCH
    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "libsdt_pbr_fluid.so"
    tmp_so = build_dir / f"libsdt_pbr_fluid.{os.getpid()}.tmp.so"
    native_dir = ENGINE_ROOT / "native"
    # One combined library, so the directory is the source of truth: the Python
    # renderer opens a single handle and binds exports from both CMake targets.
    sources = sorted(native_dir.glob("*.cpp"))
    if not sources:
        raise FileNotFoundError(f"Missing native sources in {native_dir}")
    sdt_repo = bench / "repos" / "SDT"
    sdt_objs_dir = bench / "build" / "sdt_objs"
    objs = sorted(sdt_objs_dir.glob("*.o"))
    if not objs:
        raise FileNotFoundError(f"Missing prebuilt SDT .o files in {sdt_objs_dir}")
    obj_names = {o.name for o in objs}
    missing = [name for name in REQUIRED_SDT_OBJECTS if name not in obj_names]
    if missing:
        raise FileNotFoundError(f"Incomplete SDT object directory {sdt_objs_dir}; missing required objects: {missing}")
    inc = [
        f"-I{sdt_repo / 'src'}",
        f"-I{sdt_repo / '3rdparty/json-parser'}",
        f"-I{sdt_repo / '3rdparty/json-builder'}",
    ]
    wrap_objs = []
    for src in sources:
        obj = build_dir / f"{src.stem}.o"
        subprocess.run(["g++", "-O3", "-std=c++17", "-fPIC", *inc,
                        "-c", str(src), "-o", str(obj)], check=True)
        wrap_objs.append(str(obj))
    link_cmd = ["g++", "-shared"]
    if sys.platform.startswith("linux"):
        link_cmd.append("-Wl,--no-undefined")
    link_cmd.extend([*wrap_objs, *[str(o) for o in objs], "-lm", "-o", str(tmp_so)])
    subprocess.run(link_cmd, check=True)
    lib = ctypes.CDLL(str(tmp_so))
    missing_syms = [sym for sym in REQUIRED_NATIVE_EXPORTS if not hasattr(lib, sym)]
    if missing_syms:
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(f"Built {tmp_so} is missing required native exports: {missing_syms}")
    tmp_so.replace(so_path)
    print(f"[BUILD PASS] Built {so_path} ({so_path.stat().st_size} bytes, all {len(REQUIRED_NATIVE_EXPORTS)} exports verified)", flush=True)
    return so_path


def wav_stats(mono: np.ndarray, sr: int = SR) -> dict[str, Any]:
    """Compute exact full-clip and 25 ms active-window RMS plus exact one-sided FFT spectral stats."""
    x = np.asarray(mono, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"wav_stats expects 1D mono array, got shape {x.shape}")
    if x.size == 0:
        return {"rms_dbfs": -120.0, "active_rms_dbfs": -120.0, "peak": 0.0, "crest": 0.0, "centroid_hz": 0.0, "hi2k_pct": 0.0}
    if not np.all(np.isfinite(x)):
        raise ValueError("wav_stats received non-finite audio samples (NaN or Inf)")
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    if rms < 1.0e-9:
        return {"rms_dbfs": -120.0, "active_rms_dbfs": -120.0, "peak": round(peak, 4), "crest": 0.0, "centroid_hz": 0.0, "hi2k_pct": 0.0}
    db = float(20.0 * math.log10(max(rms, 1.0e-12)))
    win = max(1, int(round(0.025 * sr)))
    # Weight each active window (including trailing partial windows) by its exact sample count!
    act_sum_sq = 0.0
    act_count = 0
    for i in range(0, len(x), win):
        seg = x[i : i + win]
        seg_sq = float(np.sum(seg * seg))
        if math.sqrt(seg_sq / len(seg)) > 1.8e-4:
            act_sum_sq += seg_sq
            act_count += len(seg)
    act_db = float(20.0 * math.log10(math.sqrt(act_sum_sq / act_count))) if act_count > 0 else db

    sp = np.abs(np.fft.rfft(x)) ** 2
    # Exact one-sided real-FFT power weights: DC and Nyquist count once; interior bins count twice.
    weights = np.full_like(sp, 2.0)
    weights[0] = 1.0
    if (len(x) % 2) == 0 and len(weights) > 1:
        weights[-1] = 1.0
    sp_one = sp * weights
    fr = np.fft.rfftfreq(len(x), d=1.0 / sr)
    tot = max(float(np.sum(sp_one)), 1.0e-30)
    cent = float(np.sum(fr * sp_one) / tot)
    hi2k = float(np.sum(sp_one[fr >= 2000.0]) / tot)
    return {
        "rms_dbfs": round(db, 2),
        "active_rms_dbfs": round(act_db, 2),
        "peak": round(peak, 4),
        "crest": round(peak / rms, 2),
        "centroid_hz": round(cent, 1),
        "hi2k_pct": round(100.0 * hi2k, 1),
    }


def write_pcm16_atomic(mono: np.ndarray, dst_path: Path, sr: int = SR, *, max_peak: float = 1.0,
                       editorial_end_taper: bool = False) -> dict[str, Any]:
    """Validate finiteness and PCM16 headroom, write stereo PCM_16 atomically, and return delivered stats."""
    x = np.asarray(mono, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"Audio buffer for {dst_path.name} must be non-empty 1D, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"Audio buffer for {dst_path.name} contains NaN/Inf")
    peak = float(np.max(np.abs(x)))
    if peak > max_peak:
        raise ValueError(
            f"Audio buffer for {dst_path.name} exceeds PCM16 headroom ({peak:.5f} > {max_peak:.5f})"
        )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.parent / f".{dst_path.stem}.{os.getpid()}.tmp.wav"
    if editorial_end_taper and len(x) >= max(2, math.ceil(.002*sr)) and x[-1] != 0.:
        count = min(len(x), max(2, round(.018*sr)))
        x = x.copy()
        x[-count:] *= .5 + .5*np.cos(np.linspace(0., np.pi, count))
    stereo = np.stack([x, x], axis=1)
    try:
        sf.write(tmp, stereo, sr, format="WAV", subtype="PCM_16")
        tmp.replace(dst_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    # Measure stats directly from the encoded PCM16 WAV written by libsndfile so metrics always match delivered audio!
    delivered, _ = sf.read(dst_path, dtype="float64")
    delivered_mono = delivered[:, 0] if delivered.ndim == 2 else delivered
    return wav_stats(delivered_mono, sr)


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def mux_mp4(src_mp4: Path, wav_p: Path, out_mp4: Path, *, editorial_end_taper: bool = False) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp4.parent / f".{out_mp4.stem}.{os.getpid()}.tmp.mp4"
    audio_filter = []
    if editorial_end_taper:
        with sf.SoundFile(wav_p) as stream:
            if stream.frames >= max(2, math.ceil(.002*stream.samplerate)):
                stream.seek(-1, 2)
                if np.any(stream.read(1)):
                    count = min(stream.frames, max(2, round(.018*stream.samplerate)))
                    audio_filter = ["-af", f"afade=t=out:ss={stream.frames-count}:ns={count-1}:curve=hsin"]
    try:
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
                "-i", str(src_mp4), "-i", str(wav_p),
                "-map", "0:v:0", "-map", "1:a:0",
                *audio_filter, "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
                "-shortest", "-movflags", "+faststart", str(tmp),
            ],
            check=True,
        )
        tmp.replace(out_mp4)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def link_or_copy(src: Path, dst: Path) -> None:
    """Atomically install hard-link (or copy fallback) at `dst` without removing previous `dst` before success."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    tmp.unlink(missing_ok=True)
    try:
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def clip_supplement_seed(slot_key: str) -> int:
    """Stable per-clip seed derived strictly from slot identity, invariant to batching or job order."""
    return 11020 + (zlib.crc32(slot_key.encode("utf-8")) & 0x7FFFFFFF)


def escape_inline_json_for_html(obj: Any) -> str:
    """Serialize strict JSON (`allow_nan=False`) safely escaped for embedding inside an HTML `<script>` element."""
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _resolve_media_path(raw_path: str, manifest_root: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    cand = (manifest_root / p).resolve()
    return cand if cand.exists() else p.resolve()


_WORKER_STATE: dict[str, Any] = {}


def _init_worker(
    sdt_so_str: str,
    res_map: dict[str, Any],
    dirs: dict[str, str] | None = None,
    assets_root: str | None = None,
    scrape_dir: str | None = None,
    mapper_root: str | None = None,
    pure_physics_only: bool = False,
) -> None:
    if str(V5_ROOT) not in sys.path:
        sys.path.insert(0, str(V5_ROOT))
    if mapper_root and mapper_root not in sys.path:
        sys.path.insert(1, mapper_root)
    scripts_dir = str(V5_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(1, scripts_dir)
    from sensetwin.sensors.audio.pbr_engine import PBRAcousticLibrary, PBRPhysicalRenderer

    lib_kwargs: dict[str, Any] = {}
    if assets_root:
        lib_kwargs["p1_v2_assets_root"] = Path(assets_root)
    if scrape_dir:
        lib_kwargs["scrape_materials_dir"] = Path(scrape_dir)
    lib = PBRAcousticLibrary(**lib_kwargs)
    renderer = PBRPhysicalRenderer(lib, sdt_fluid_so_path=Path(sdt_so_str))
    eff_dirs = dirs or {
        "out": str(OUT_DIR),
        "final_vid": str(FINAL_VID_DIR),
        "final_wav": str(FINAL_WAV_DIR),
        "phys_vid": str(PHYS_VID_DIR),
        "phys_wav": str(PHYS_WAV_DIR),
        "supp_vid": str(SUPP_VID_DIR),
        "supp_wav": str(SUPP_WAV_DIR),
    }
    _WORKER_STATE["lib"] = lib
    _WORKER_STATE["renderer"] = renderer
    _WORKER_STATE["res_map"] = res_map
    _WORKER_STATE["dirs"] = {k: Path(v) for k, v in eff_dirs.items()}
    _WORKER_STATE["pure_physics_only"] = bool(pure_physics_only)


def _render_one_slot(job: dict[str, Any]) -> dict[str, Any]:
    from sensetwin.sensors.audio.pbr_engine import compile_generic_channels, extract_scene_observation
    from sensetwin.sensors.audio.pbr_engine.supplement import (
        _is_fluid_supplement_eligible,
    )

    renderer = _WORKER_STATE["renderer"]
    res_map = _WORKER_STATE["res_map"]
    dirs = _WORKER_STATE["dirs"]
    pure_only = _WORKER_STATE["pure_physics_only"]
    row = dict(job["row"])
    ver = job["version"]
    dur_s = job["duration_s"]
    slot_key = job["slot_key"]
    src_vid = Path(job["src_vid"])

    from sensetwin.sensors.audio.pbr_engine.release_materials import material_hints
    row["material_hints"] = material_hints(row.get("base_prompt") or "")
    row["scene_channels"] = compile_generic_channels(row, res_map[ver])
    obs = extract_scene_observation(row, res_map[ver], duration_s=dur_s)
    phys_mono, meta_r = renderer.render_mono_48k(obs)

    phys_wav_p = dirs["phys_wav"] / f"{slot_key}_phys.wav"
    st_phys = write_pcm16_atomic(phys_mono, phys_wav_p, SR)

    phys_mp4_p = dirs["phys_vid"] / f"{slot_key}_phys.mp4"
    mux_mp4(src_vid, phys_wav_p, phys_mp4_p, editorial_end_taper=True)

    needs_fluid_supp = (not pure_only) and _is_fluid_supplement_eligible(obs)
    if not needs_fluid_supp:
        link_or_copy(phys_wav_p, dirs["final_wav"] / f"{slot_key}.wav")
        link_or_copy(phys_mp4_p, dirs["final_vid"] / f"{slot_key}.mp4")

    return {
        "slot_key": slot_key,
        "id": job["id"],
        "family": job["family"],
        "variant": job["variant"],
        "version": ver,
        "title_zh": job["title_zh"],
        "duration_s": dur_s,
        "variant_desc": job["variant_desc"],
        "src_vid": str(src_vid),
        "mechanism": str(meta_r.get("mechanism", obs.mechanism_kind)),
        "provenance_note": obs.provenance_note,
        "verified_non_contact": bool(obs.verified_non_contact),
        "needs_fluid_supp": needs_fluid_supp,
        "fluid_submode": obs.fluid_submode,
        "granular_submode": obs.granular_submode,
        "viscosity_cst": obs.viscosity_cst,
        "events_times_s": [round(e.time_s, 3) for e in obs.events[:20]],
        "events_count": len(obs.events),
        "droplets_count": len(obs.droplet_events),
        "v53_phys_stats": st_phys,
        "v53_supp_stats": None,
        "old_mp4_rel": job.get("old_mp4_rel") or f"../{job['old_rel_mp4']}",
        "old_stats": job["old_stats"],
        "rel_phys_mp4": f"phys_videos/{phys_mp4_p.name}",
        "rel_phys_wav": f"phys_wavs/{phys_wav_p.name}",
        "rel_supp_mp4": None,
        "rel_supp_wav": None,
        "rel_final_mp4": f"final_videos/{slot_key}.mp4",
        "rel_final_wav": f"final_wavs/{slot_key}.wav",
        "row": row,
    }


def build_full_364_html(report: dict[str, Any]) -> str:
    rev = str(report.get("engine_revision") or ENGINE_REVISION)
    rev_html = html_mod.escape(rev, quote=True)
    slots_json = escape_inline_json_for_html(report["slots"])
    rev_json = escape_inline_json_for_html(rev)
    total_n = int(report.get("total_slots", len(report.get("slots", []))))
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OmniSense 91×4 ({total_n}) PBR Acoustic Engine {rev_html} 交付与对比验收台</title>
<style>
  :root {{
    --bg: #0c1017; --panel: #151b26; --panel2: #1c2433; --border: #2b364b;
    --text: #e8edf7; --muted: #94a3b8; --green: #22c55e; --blue: #3b82f6; --purple: #a855f7; --amber: #f59e0b; --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ position: sticky; top: 0; z-index: 100; background: rgba(12,16,23,0.96); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); padding: 12px 22px; }}
  .top-row {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }}
  h1 {{ margin: 0; font-size: 17px; font-weight: 700; }}
  .sub {{ font-size: 12px; color: var(--muted); }}
  .filter-bar {{ display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; align-items: center; }}
  .fbtn {{ cursor: pointer; background: var(--panel2); color: var(--muted); border: 1px solid var(--border); padding: 5px 11px; border-radius: 6px; font-size: 12.5px; font-weight: 600; }}
  .fbtn:hover {{ color: #fff; border-color: var(--blue); }}
  .fbtn.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; }}
  .search-in {{ background: #0f141e; border: 1px solid var(--border); color: var(--text); padding: 5px 11px; border-radius: 6px; font-size: 12.5px; min-width: 220px; }}
  .btn-copy {{ cursor: pointer; background: #16a34a; border: 1px solid #22c55e; color: #fff; padding: 6px 12px; border-radius: 6px; font-size: 12.5px; font-weight: 600; }}
  main {{ max-width: 1620px; margin: 0 auto; padding: 16px 22px 70px; }}
  .banner {{ background: #131b29; border: 1px solid #283a56; border-radius: 10px; padding: 11px 16px; margin-bottom: 16px; font-size: 13px; color: #cbd5e1; }}
  .slot-card {{ background: var(--panel); border: 1.5px solid var(--border); border-radius: 11px; padding: 13px 15px; margin-bottom: 14px; }}
  .slot-card.st-ok {{ border-color: rgba(34,197,94,0.8); }}
  .slot-card.st-tune {{ border-color: rgba(245,158,11,0.85); }}
  .slot-card.st-bad {{ border-color: rgba(239,68,68,0.9); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 6px; }}
  .slot-id {{ font-size: 15px; font-weight: 700; color: #fff; margin-right: 8px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 5px; font-size: 11.5px; font-weight: 600; background: #1e3a5f; color: #93c5fd; margin-right: 6px; }}
  .phys-tag {{ background: rgba(45,212,191,0.1); border: 1px solid rgba(45,212,191,0.3); color: #99f6e4; padding: 4px 10px; border-radius: 6px; font-size: 12px; margin-bottom: 8px; }}
  .vgrid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .vgrid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; }}
  @media (max-width: 1100px) {{ .vgrid-2, .vgrid-3 {{ grid-template-columns: 1fr; }} }}
  .vcol {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 9px; }}
  .vcol.v-final {{ border-color: rgba(34,197,94,0.55); }}
  .vcol.v-supp {{ border-color: rgba(168,85,247,0.55); }}
  .col-hdr {{ font-size: 12px; font-weight: 600; margin-bottom: 5px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 4px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11px; color: var(--muted); background: rgba(0,0,0,0.35); padding: 1px 6px; border-radius: 4px; }}
  video {{ width: 100%; border-radius: 6px; background: #000; max-height: 295px; display: block; }}
  .audit-row {{ margin-top: 9px; padding-top: 8px; border-top: 1px solid #263145; display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .abtn {{ cursor: pointer; border: 1px solid var(--border); background: #121722; color: var(--muted); font-size: 12px; padding: 5px 10px; border-radius: 6px; font-weight: 600; }}
  .abtn.on-ok {{ background: #15803d; border-color: #22c55e; color: #fff; }}
  .abtn.on-tune {{ background: #b45309; border-color: #f59e0b; color: #fff; }}
  .abtn.on-bad {{ background: #b91c1c; border-color: #ef4444; color: #fff; }}
  .note-in {{ flex: 1; min-width: 220px; background: #0e131b; border: 1px solid #2d3748; color: var(--text); font-size: 12.5px; padding: 5px 9px; border-radius: 6px; }}
  .pager {{ display: flex; justify-content: center; gap: 10px; margin-top: 18px; align-items: center; }}
  .toast {{ position: fixed; bottom: 22px; right: 22px; background: #16a34a; color: #fff; padding: 10px 16px; border-radius: 8px; font-size: 13px; font-weight: 600; display: none; z-index: 999; }}
</style>
</head>
<body>
<header>
  <div class="top-row">
    <div>
      <h1 id="pageTitle"></h1>
      <div class="sub">纯物理 SI 声学求解器 · 48 kHz 交付与对照验收台</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span class="badge" id="statCount" style="font-size:12.5px;padding:5px 10px;">显示 0 条</span>
      <button class="btn-copy" id="btnCopy">📋 复制已标反馈</button>
    </div>
  </div>
  <div class="filter-bar" id="filterBar">
    <button class="fbtn active" data-f="FOCUS20">🔧 重点修缮组 (P2/21–22, P3/07, P6/08, P6/10)</button>
    <button class="fbtn" data-f="PILOT26">🌟 26 条痛点样片</button>
    <button class="fbtn" data-f="P1">P1 刚体碰撞</button>
    <button class="fbtn" data-f="P2">P2 滑滚与机构</button>
    <button class="fbtn" data-f="P3">P3 弹性卡扣拔塞</button>
    <button class="fbtn" data-f="P4">P4 柔性织物海绵</button>
    <button class="fbtn" data-f="P5">P5 撕裂破碎切割</button>
    <button class="fbtn" data-f="P6">P6 流体倾倒搅拌</button>
    <button class="fbtn" data-f="P7">P7 颗粒倾倒舀取</button>
    <button class="fbtn" data-f="ALL">全部 (分页)</button>
    <input class="search-in" id="searchIn" placeholder="搜索任务 ID / 中文名 / 机理...">
  </div>
</header>
<main>
  <div class="banner" id="bannerText"></div>
  <div id="listRoot"></div>
  <div class="pager" id="pagerRoot"></div>
</main>
<div class="toast" id="toast"></div>
<script>
const SLOTS = {slots_json};
const REV = {rev_json};
const SKEY = "omnisense_full364_feedback_" + REV;
let fb = {{}};
try {{ fb = JSON.parse(localStorage.getItem(SKEY) || "{{}}"); }} catch(e) {{}}
let curFilter = "FOCUS20";
let curQuery = "";
let curPage = 0;
const PAGE_SIZE = 24;

document.getElementById("pageTitle").textContent = "OmniSense 91×4 (" + SLOTS.length + ") PBR Acoustic Engine " + REV + " 交付验收台";
document.getElementById("bannerText").textContent = "全量 " + SLOTS.length + " 条 " + REV + " 48kHz 成片已就绪：绿框为当前交付成片，右栏为旧版对照。";

function pauseOthers(cur) {{
  document.querySelectorAll("video").forEach(v => {{ if (v !== cur && !v.paused) v.pause(); }});
}}

function showToast(msg, ok) {{
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.style.background = ok ? "#16a34a" : "#b91c1c";
  t.style.display = "block";
  setTimeout(() => {{ t.style.display = "none"; }}, 2200);
}}

function filteredSlots() {{
  return SLOTS.filter(s => {{
    if (curFilter === "FOCUS20" && !(s.id.startsWith("P2/21") || s.id.startsWith("P2/22") || s.id.startsWith("P3/07") || s.id.startsWith("P6/08") || s.id.startsWith("P6/10"))) return false;
    else if (curFilter === "PILOT26" && !s.is_pilot26) return false;
    else if (["P1","P2","P3","P4","P5","P6","P7"].includes(curFilter) && s.family !== curFilter) return false;
    if (curQuery) {{
      const q = curQuery.toLowerCase();
      const hay = (s.id + ":" + s.variant + " " + s.title_zh + " " + s.mechanism + " " + s.variant_desc).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
}}

function makeVideoCol(cls, titleText, titleColor, statsText, srcUrl) {{
  const col = document.createElement("div");
  col.className = "vcol" + (cls ? " " + cls : "");
  const hdr = document.createElement("div");
  hdr.className = "col-hdr";
  const spTitle = document.createElement("span");
  spTitle.style.color = titleColor;
  spTitle.textContent = titleText;
  const spMono = document.createElement("span");
  spMono.className = "mono";
  spMono.textContent = statsText;
  hdr.appendChild(spTitle);
  hdr.appendChild(spMono);
  const vid = document.createElement("video");
  vid.controls = true;
  vid.preload = "none";
  vid.src = srcUrl;
  vid.addEventListener("play", () => pauseOthers(vid));
  col.appendChild(hdr);
  col.appendChild(vid);
  return col;
}}

function renderPage() {{
  const list = filteredSlots();
  const totalPages = Math.max(1, Math.ceil(list.length / PAGE_SIZE));
  if (curPage >= totalPages) curPage = 0;
  const slice = list.slice(curPage * PAGE_SIZE, (curPage + 1) * PAGE_SIZE);
  document.getElementById("statCount").textContent = "当前筛选 " + list.length + " 条 (第 " + (curPage + 1) + "/" + totalPages + " 页)";

  const listRoot = document.getElementById("listRoot");
  listRoot.replaceChildren();
  slice.forEach(it => {{
    const st = fb[it.slot_key] || {{ status: "", note: "" }};
    const hasSupp = Boolean(it.rel_supp_mp4);
    const card = document.createElement("div");
    card.className = "slot-card" + (st.status ? " st-" + st.status : "");

    const head = document.createElement("div");
    head.className = "card-head";
    const left = document.createElement("div");
    const slotId = document.createElement("span");
    slotId.className = "slot-id";
    slotId.textContent = it.id + ":" + it.variant;
    const bTitle = document.createElement("span");
    bTitle.className = "badge";
    bTitle.textContent = it.title_zh || "";
    const bMeta = document.createElement("span");
    bMeta.className = "badge";
    bMeta.style.background = "#1f2937";
    bMeta.style.color = "#cbd5e1";
    bMeta.textContent = it.duration_s + "s · " + it.version + " · " + it.mechanism;
    left.append(slotId, bTitle, bMeta);
    const desc = document.createElement("div");
    desc.style.fontSize = "12px";
    desc.style.color = "#94a3b8";
    desc.textContent = it.variant_desc || "";
    head.append(left, desc);

    const ptag = document.createElement("div");
    ptag.className = "phys-tag";
    ptag.textContent = REV + " 物理溯源：" + (it.provenance_note || "") +
      " | 离散事件: " + it.events_count + " | 液滴/气泡: " + it.droplets_count +
      (it.verified_non_contact ? " | 零接触物理静音" : "");

    const vgrid = document.createElement("div");
    vgrid.className = hasSupp ? "vgrid-3" : "vgrid-2";
    if (hasSupp && it.v53_supp_stats) {{
      vgrid.appendChild(makeVideoCol(
        "v-supp",
        REV + " 交付主版 (物理主干 + 液体细纹理)",
        "#c084fc",
        "act " + it.v53_supp_stats.active_rms_dbfs + "dB | pk " + it.v53_supp_stats.peak,
        it.rel_supp_mp4
      ));
    }}
    const ps = it.v53_phys_stats || {{}};
    vgrid.appendChild(makeVideoCol(
      "v-final",
      REV + " 纯物理 48kHz 直出 " + (hasSupp ? "(干声对照)" : "(交付主版)"),
      "#4ade80",
      "act " + ps.active_rms_dbfs + "dB | pk " + ps.peak + " | >2k " + ps.hi2k_pct + "%",
      it.rel_phys_mp4
    ));
    vgrid.appendChild(makeVideoCol(
      "",
      "旧版基线对照",
      "#94a3b8",
      "RMS " + ((it.old_stats && it.old_stats.rms_dbfs != null) ? it.old_stats.rms_dbfs : "-") + "dB",
      it.old_mp4_rel
    ));

    const arow = document.createElement("div");
    arow.className = "audit-row";
    [
      ["ok", "✅ 可过", "on-ok"],
      ["tune", "🔧 微调", "on-tune"],
      ["bad", "🚩 问题", "on-bad"],
    ].forEach(([code, label, cls]) => {{
      const btn = document.createElement("button");
      btn.className = "abtn" + (st.status === code ? " " + cls : "");
      btn.textContent = label;
      btn.addEventListener("click", () => setSt(it.slot_key, code));
      arow.appendChild(btn);
    }});
    const inp = document.createElement("input");
    inp.className = "note-in";
    inp.placeholder = "备注（自动保存）...";
    inp.value = st.note || "";
    inp.addEventListener("input", () => setNote(it.slot_key, inp.value));
    arow.appendChild(inp);

    card.append(head, ptag, vgrid, arow);
    listRoot.appendChild(card);
  }});

  const pagerRoot = document.getElementById("pagerRoot");
  pagerRoot.replaceChildren();
  if (totalPages > 1) {{
    const prev = document.createElement("button");
    prev.className = "fbtn";
    prev.disabled = curPage === 0;
    prev.textContent = "⬅ 上一页";
    prev.addEventListener("click", () => goPage(curPage - 1));
    const lbl = document.createElement("span");
    lbl.style.fontSize = "13px";
    lbl.style.color = "#cbd5e1";
    lbl.textContent = "第 " + (curPage + 1) + " / " + totalPages + " 页";
    const next = document.createElement("button");
    next.className = "fbtn";
    next.disabled = curPage >= totalPages - 1;
    next.textContent = "下一页 ➡";
    next.addEventListener("click", () => goPage(curPage + 1));
    pagerRoot.append(prev, lbl, next);
  }}
}}

function goPage(p) {{ curPage = p; renderPage(); window.scrollTo({{top:0, behavior:'smooth'}}); }}
function setSt(sk, v) {{
  fb[sk] = fb[sk] || {{ status: "", note: "" }};
  fb[sk].status = (fb[sk].status === v) ? "" : v;
  localStorage.setItem(SKEY, JSON.stringify(fb));
  renderPage();
}}
function setNote(sk, v) {{
  fb[sk] = fb[sk] || {{ status: "", note: "" }};
  fb[sk].note = v;
  localStorage.setItem(SKEY, JSON.stringify(fb));
}}

document.querySelectorAll("#filterBar .fbtn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#filterBar .fbtn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curFilter = btn.dataset.f;
    curPage = 0;
    renderPage();
  }});
}});
document.getElementById("searchIn").addEventListener("input", (e) => {{
  curQuery = e.target.value.trim();
  curPage = 0;
  renderPage();
}});
document.getElementById("btnCopy").addEventListener("click", async () => {{
  const lbl = {{ ok: "可过", tune: "微调", bad: "问题" }};
  let lines = ["# OmniSense 364 (" + REV + ") 抽检反馈", ""];
  SLOTS.forEach(it => {{
    const s = fb[it.slot_key];
    if (s && (s.status || (s.note && s.note.trim()))) {{
      lines.push("- **" + it.id + ":" + it.variant + "** (" + it.title_zh + ") [" + (lbl[s.status] || "备注") + "] " + (s.note || ""));
    }}
  }});
  if (lines.length <= 2) lines.push("- （暂无标记）");
  try {{
    await navigator.clipboard.writeText(lines.join("\\n"));
    showToast("已复制反馈清单！", true);
  }} catch(e) {{
    showToast("复制失败：请检查浏览器剪贴板权限", false);
  }}
}});
renderPage();
</script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Render full 364-slot PBR Acoustic Engine release.")
    ap.add_argument("--base", type=Path, default=BASE, help="Deployment base directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <base>/omnisense-364-v33-av-gallery/v53_full_364)")
    ap.add_argument("--assets-root", type=Path, default=None, help="Override p1-v2-assets root for PBRAcousticLibrary")
    ap.add_argument("--scrape-dir", type=Path, default=None, help="Override measured ScrapeMaterials directory")
    ap.add_argument("--workers", type=int, default=8, help="Parallel CPU worker process count")
    ap.add_argument("--pure-physics-only", action="store_true", help="Skip Phase 2 external WorldSonus supplement and publish pure-physics tracks")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    base = args.base
    os_bench = base / "open-source-audio-bench"
    mapper_root = base / "wave-a-work" / "repo"
    runtime_root = base / "runtime"
    can_root = base / "channel-release" / "verified-simulation"
    res_can_path = base / "channel-release-v2" / "resources.json"
    st_root = base / "wave-b-osl" / "wave_c_release_staging"
    res_wc_path = st_root / "resources.used.json"
    man_wc_path = st_root / "manifests" / "wave_c_release_65.json"
    gal33_dir = base / "omnisense-364-v33-av-gallery"
    ov_we = gal33_dir / "wave_e_overlay"
    res_we_path = ov_we / "resources.wave_e.json"
    man_we_path = ov_we / "wave_e_16_manifest.json"
    out_dir = args.out_dir if args.out_dir is not None else (gal33_dir / "v53_full_364")

    dirs = {
        "out": out_dir,
        "final_vid": out_dir / "final_videos",
        "final_wav": out_dir / "final_wavs",
        "phys_vid": out_dir / "phys_videos",
        "phys_wav": out_dir / "phys_wavs",
        "supp_vid": out_dir / "supp_videos",
        "supp_wav": out_dir / "supp_wavs",
    }

    if str(V5_ROOT) not in sys.path:
        sys.path.insert(0, str(V5_ROOT))
    if str(mapper_root) not in sys.path:
        sys.path.insert(1, str(mapper_root))
    scripts_dir = str(V5_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(1, scripts_dir)

    verify_zero_cheating_invariants()
    sdt_so = build_sdt_pbr_so(os_bench_root=os_bench)

    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    av_man = json.loads((gal33_dir / "manifest_364_av.json").read_text(encoding="utf-8"))
    validate_release_manifest(av_man["slots"])

    res_map = {
        "canonical": json.loads(res_can_path.read_text(encoding="utf-8")),
        "wave_c": json.loads(res_wc_path.read_text(encoding="utf-8")),
        "wave_e": json.loads(res_we_path.read_text(encoding="utf-8")),
    }
    can_map: dict[tuple[str, str], dict[str, Any]] = {}
    for v in ("A", "B", "C", "D"):
        for r in json.loads((can_root / "manifests" / f"{v}.json").read_text(encoding="utf-8"))["tasks"]:
            rc = dict(r)
            rc.setdefault("variant", v)
            if rc.get("driver_rel") and (can_root / rc["driver_rel"]).is_file():
                rc["driver"] = str((can_root / rc["driver_rel"]).resolve())
            can_map[(r["id"], v)] = rc
    wc_map = {(r["id"], r["variant"]): dict(r) for r in json.loads(man_wc_path.read_text(encoding="utf-8"))["tasks"]}
    we_map = {(r["id"], r["variant"]): dict(r) for r in json.loads(man_we_path.read_text(encoding="utf-8"))["tasks"]}

    jobs: list[dict[str, Any]] = []
    for s33 in av_man["slots"]:
        tid, var, ver = s33["id"], s33["variant"], s33["version"]
        if ver == "canonical":
            row = dict(can_map[(tid, var)])
            src_vid = _resolve_media_path(row["video"], can_root)
        elif ver == "wave_c":
            row = dict(wc_map[(tid, var)])
            src_vid = _resolve_media_path(row["paired_mp4_path"] if row.get("paired_mp4_path") else row["video"], st_root)
        else:
            row = dict(we_map[(tid, var)])
            src_vid = _resolve_media_path(row["video"], ov_we)
        if not src_vid.is_file():
            raise FileNotFoundError(f"Missing source video for {s33['slot_key']}: {src_vid}")
        row["variant"] = var
        row["base_prompt"] = str(s33.get("base_prompt") or row.get("prompt") or "")
        row.setdefault("prompt", row["base_prompt"])
        pr_v = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration:format=duration", "-of", "json", str(src_vid)],
                stdin=subprocess.DEVNULL,
            )
        )
        dur_s = round(float(pr_v["streams"][0].get("duration") or pr_v["format"]["duration"]), 6)
        jobs.append({
            "slot_key": s33["slot_key"],
            "id": tid,
            "family": tid.split("/")[0],
            "variant": var,
            "version": ver,
            "title_zh": s33["title_zh"],
            "duration_s": dur_s,
            "variant_desc": str(row.get("variant_prompt") or s33.get("prompt") or ""),
            "src_vid": str(src_vid),
            "old_rel_mp4": s33["rel_mp4"],
            "old_mp4_rel": os.path.relpath(gal33_dir / s33["rel_mp4"], out_dir).replace("\\", "/"),
            "old_stats": s33.get("audio_24k", {}),
            "row": row,
        })

    n_workers = max(1, int(args.workers))
    print(f"=== Phase 1: Parallel {n_workers}-Worker 48 kHz PBR {ENGINE_REVISION} Synthesis & Muxing ({len(jobs)} slots) ===", flush=True)
    dirs_str = {k: str(v) for k, v in dirs.items()}
    results_by_key: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(
            str(sdt_so),
            res_map,
            dirs_str,
            str(args.assets_root) if args.assets_root else None,
            str(args.scrape_dir) if args.scrape_dir else None,
            str(mapper_root),
            bool(args.pure_physics_only),
        ),
    ) as pool:
        futs = {pool.submit(_render_one_slot, j): j["slot_key"] for j in jobs}
        done_n = 0
        for fut in as_completed(futs):
            rec = fut.result()
            results_by_key[rec["slot_key"]] = rec
            done_n += 1
            if done_n % 40 == 0 or done_n == len(jobs):
                print(f"  [Phase 1 Progress] {done_n}/{len(jobs)} slots rendered ({time.time()-t0:.1f}s)", flush=True)

    ordered_recs = [results_by_key[j["slot_key"]] for j in jobs]
    supp_recs = [r for r in ordered_recs if r["needs_fluid_supp"]]
    print(f"=== Phase 2: Per-Clip Seeded WorldSonus Fluid Supplement ({len(supp_recs)} clips) ===", flush=True)

    if supp_recs:
        import torch
        if str(runtime_root) not in sys.path:
            sys.path.insert(0, str(runtime_root))
        from sensetwin.sensors.audio.pbr_engine import WorldSonusFluidSupplement, extract_scene_observation, select_fluid_supplement_prompt
        from worldsonus.checkpoint import load_model
        from worldsonus.codec import AudioDecoder, denormalize_latents, load_latent_stats
        from worldsonus.control_experiment import make_adapter
        from worldsonus.direct_text import load_conditioned_weights
        from worldsonus.features import encode_prompts
        from worldsonus.flow import FlowHead
        from worldsonus.peak_controls import peak_controls
        from worldsonus.streaming import StreamingGenerator, StreamingGuidance

        supplementer = WorldSonusFluidSupplement(supplement_rel_db=-6.5)
        res_can = res_map["canonical"]
        assets = Path(res_can["model_assets"])
        ckpt = Path(res_can["checkpoint"])

        with torch.inference_mode():
            f_prompts = []
            for r in supp_recs:
                obs_s = extract_scene_observation(r["row"], res_map[r["version"]], duration_s=r["duration_s"])
                p_txt = select_fluid_supplement_prompt(obs_s)
                if p_txt is None:
                    raise RuntimeError(f"Missing supplement prompt for {r['slot_key']}")
                r["supp_prompt"] = p_txt
                f_prompts.append(p_txt)

            text_map = dict(encode_prompts(sorted(set(f_prompts)), str(assets / "text")))
            model = load_model(assets / "worldsonus.pt", device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
            decoder = AudioDecoder.from_checkpoint(str(assets / "audio_codec.pt"), device="cuda").eval().requires_grad_(False)
            mean, std = [x.cuda() for x in load_latent_stats(str(assets / "z_stats.pt"))]
            head = FlowHead().cuda().to(torch.bfloat16)
            adapter = make_adapter("peaks").cuda().eval().requires_grad_(False)
            load_conditioned_weights(head, adapter, ckpt)
            model.diffloss.diffusion_head = head.eval().requires_grad_(False)

            # Process each clip with its own slot-derived seed so output is invariant to unrelated jobs.
            for idx_s, r in enumerate(supp_recs, start=1):
                sk = r["slot_key"]
                w_data, _ = sf.read(out_dir / r["rel_phys_wav"], dtype="float32")
                pm = w_data[:, 0] if w_data.ndim == 2 else w_data
                nc = (len(pm) + 4799) // 4800
                pad_len = nc * 4800
                pm_pad = np.pad(pm, (0, pad_len - len(pm))) if pad_len > len(pm) else pm
                st2 = torch.from_numpy(np.stack([pm_pad, pm_pad], axis=0).astype(np.float32))
                c19 = peak_controls(st2).detach().cpu()
                ctrl_b = torch.zeros((1, nc, 12, 19), dtype=torch.float32)
                avail_b = torch.zeros((1, nc, 12), dtype=torch.bool)
                nc_use = min(nc, c19.shape[0])
                ctrl_b[0, :nc_use] = c19[:nc_use]
                avail_b[0, :nc_use] = True
                pt = text_map[r["supp_prompt"]]

                waves_b = []
                with StreamingGenerator(
                    model,
                    num_chunks=nc,
                    batch_size=1,
                    seed=clip_supplement_seed(sk),
                    steps=15,
                    guidance=StreamingGuidance(video_cfg=1.0, local_video_cfg=1.0, direct_text_cfg=1.0),
                    prompt_embedding=pt["prompt_embedding"],
                    prompt_mask=pt["prompt_mask"],
                ) as stream, decoder.stream() as codec:
                    for k in range(nc):
                        residual = adapter(ctrl_b[:, k].cuda(), peaks_available=avail_b[:, k].cuda())
                        z = stream.push(None, physics_residual=residual)
                        waves_b.append(codec.push(denormalize_latents(z, mean, std).transpose(1, 2)).cpu())

                wav_full = torch.cat(waves_b, dim=-1).float().numpy()
                obs = extract_scene_observation(r["row"], res_map[r["version"]], duration_s=r["duration_s"])
                neu_mono = wav_full[0, 0, : len(pm)]
                supp_mono = supplementer.blend(pm, neu_mono, obs)

                supp_wav_p = dirs["supp_wav"] / f"{sk}_supp.wav"
                st_supp = write_pcm16_atomic(supp_mono, supp_wav_p, SR)
                r["v53_supp_stats"] = st_supp
                supp_mp4_p = dirs["supp_vid"] / f"{sk}_supp.mp4"
                mux_mp4(Path(r["src_vid"]), supp_wav_p, supp_mp4_p, editorial_end_taper=True)
                r["rel_supp_mp4"] = f"supp_videos/{supp_mp4_p.name}"
                r["rel_supp_wav"] = f"supp_wavs/{supp_wav_p.name}"

                link_or_copy(supp_wav_p, dirs["final_wav"] / f"{sk}.wav")
                link_or_copy(supp_mp4_p, dirs["final_vid"] / f"{sk}.mp4")
                if idx_s % 10 == 0 or idx_s == len(supp_recs):
                    print(f"  [Phase 2 Progress] Completed {idx_s}/{len(supp_recs)} fluid clips ({time.time()-t0:.1f}s)", flush=True)

    # Verify all final deliverables exist on disk BEFORE publishing the release manifest.
    for r in ordered_recs:
        for rel_key in ("rel_phys_wav", "rel_phys_mp4", "rel_final_wav", "rel_final_mp4"):
            p_chk = out_dir / r[rel_key]
            if not p_chk.is_file() or p_chk.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty deliverable for {r['slot_key']}: {p_chk}")

    clean_slots = []
    for r in ordered_recs:
        rc = {k: v for k, v in r.items() if k not in ("row", "supp_prompt")}
        rc["is_pilot26"] = f"{r['id']}:{r['variant']}" in PILOT_26_SLOTS
        clean_slots.append(rc)

    report = {
        "schema": "omnisense_364_pbr_delivery_v2",
        "engine_revision": ENGINE_REVISION,
        "pure_physics_only": bool(args.pure_physics_only),
        "total_slots": len(clean_slots),
        "supplemented_fluid_slots": len(supp_recs),
        "silent_non_contact_slots": sum(1 for x in clean_slots if x["verified_non_contact"]),
        "wall_seconds": round(time.time() - t0, 2),
        "slots": clean_slots,
    }
    write_text_atomic(
        out_dir / "v53_full_364_manifest.json",
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
    )
    write_text_atomic(out_dir / "index.html", build_full_364_html(report))

    # Relink pilot_v52_26 atomically ONLY when rendering into the default gallery output directory.
    p26_dir = gal33_dir / "pilot_v52_26"
    if out_dir.resolve() == (gal33_dir / "v53_full_364").resolve() and (p26_dir / "videos").is_dir():
        synced_26 = 0
        for r in ordered_recs:
            if f"{r['id']}:{r['variant']}" in PILOT_26_SLOTS:
                sk = r["slot_key"]
                link_or_copy(out_dir / r["rel_phys_mp4"], p26_dir / "videos" / f"{sk}_v52_phys.mp4")
                link_or_copy(out_dir / r["rel_phys_wav"], p26_dir / "wavs" / f"{sk}_v52_phys.wav")
                if r.get("rel_supp_mp4"):
                    link_or_copy(out_dir / r["rel_supp_mp4"], p26_dir / "videos" / f"{sk}_v52_supp.mp4")
                    link_or_copy(out_dir / r["rel_supp_wav"], p26_dir / "wavs" / f"{sk}_v52_supp.wav")
                synced_26 += 1
        print(f"[SYNC PASS] Atomically relinked {synced_26} pilot clips in {p26_dir}", flush=True)

    print(
        f"\n=== ALL {len(clean_slots)} CLIPS RENDERED & MUXED ({ENGINE_REVISION}) IN {time.time() - t0:.1f}s -> {out_dir / 'index.html'} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

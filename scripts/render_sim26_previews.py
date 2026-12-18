"""Render studio OVRTX preview clips & extract 2x2 storyboard keyframes for Sim-26 tasks (PIL + imageio/ffmpeg)."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw

from sensetwin.envs.sim2real_bench.harness import run_benchmark_task
from sensetwin.envs.sim2real_bench.sim26_registry import sim26_all_tasks


def _read_video_frames(mp4_path: Path) -> list[np.ndarray]:
    try:
        arr = iio.imread(str(mp4_path), plugin="pyav")
        if arr is not None and len(arr) >= 4:
            return [arr[i] for i in range(len(arr))]
    except Exception:
        pass
    # Fallback via system ffmpeg -> temporary PNGs at 2 fps
    with tempfile.TemporaryDirectory(prefix="sim26_ff_") as td:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp4_path), "-vf", "fps=2,scale=640:480", f"{td}/f_%04d.png"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        pngs = sorted(Path(td).glob("f_*.png"))
        return [np.asarray(Image.open(p).convert("RGB")) for p in pngs]


def make_storyboard_jpg(mp4_path: Path, out_jpg: Path, label: str) -> bool:
    frames_all = _read_video_frames(mp4_path)
    n = len(frames_all)
    if n < 4:
        return False
    # Pick 4 informative keyframes across episode progress (15%, 42%, 68%, 92%)
    idxs = [max(0, min(n - 1, int(n * f))) for f in (0.15, 0.42, 0.68, 0.92)]
    tiles = [
        Image.fromarray(frames_all[idx]).convert("RGB").resize((640, 480), Image.Resampling.LANCZOS)
        for idx in idxs
    ]
    grid = Image.new("RGB", (1280, 960), (16, 22, 20))
    grid.paste(tiles[0], (0, 0))
    grid.paste(tiles[1], (640, 0))
    grid.paste(tiles[2], (0, 480))
    grid.paste(tiles[3], (640, 480))
    draw = ImageDraw.Draw(grid)
    # Subtle crisp 2px crosshair divider + bottom-left status badge
    draw.line([(640, 0), (640, 960)], fill=(28, 38, 34), width=2)
    draw.line([(0, 480), (1280, 480)], fill=(28, 38, 34), width=2)
    bw = min(1240, 24 + len(label) * 9)
    draw.rectangle([14, 922, 14 + bw, 950], fill=(18, 32, 28))
    draw.text((24, 930), label, fill=(235, 248, 242))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_jpg, format="JPEG", quality=88)
    return True


def _find_mp4(tdir: Path) -> Path | None:
    for name in ("video_silent.mp4", "video.mp4", "preview.mp4"):
        p = tdir / name
        if p.is_file():
            return p
    mp4s = sorted(tdir.glob("*.mp4"))
    return mp4s[0] if mp4s else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_ids", nargs="+")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "sim26_previews")
    args = ap.parse_args()

    tasks = sim26_all_tasks()
    summary_path = args.out_dir / "render_summary.json"
    merged = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    for tid in args.task_ids:
        jpg = args.out_dir / f"sim26_{tid}.jpg"
        if jpg.is_file() and not args.force:
            print(f"SKIP {tid}: already exists ({jpg})", flush=True)
            continue
        t = tasks[tid]
        # Crisp 640x480 OVRTX render (~2.5x faster than 1280x960, crystal clear for 2x2 storyboard QA!)
        t.video_width = 640
        t.video_height = 480
        tt = "gelsight" if t.robot_mode == "aloha_bimanual" else "xense"
        tdir = args.out_dir / tid
        try:
            rep = run_benchmark_task(t, out_dir=tdir, headless=False, variant_id=0, seed=args.seed, tactile_type=tt)
            mp4 = _find_mp4(tdir)
            made = make_storyboard_jpg(mp4, jpg, f"{tid} | L40 OVRTX | pass={rep['success']}") if mp4 else False
            merged[tid] = {"success": bool(rep["success"]), "storyboard": str(jpg) if made else None, "metrics": rep.get("metrics", {})}
            print(f"RENDERED {tid}: success={rep['success']} mp4={mp4.name if mp4 else None} storyboard={made}", flush=True)
        except Exception as exc:
            merged[tid] = {"success": False, "error": str(exc)}
            print(f"ERROR {tid}: {exc}", flush=True)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(merged, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

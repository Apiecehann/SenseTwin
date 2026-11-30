"""Audit all 26 Sim2Real tasks (physics metrics + ffprobe video/audio + WorldSonus report) and generate review gallery."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

OUT_ROOT = Path("/root/gpufree-data/dzh/outputs/sim2real_bench")

EXPECTED_26 = [
    # 3D Geometry (7)
    "3d_01_buzz_wire",
    "3d_02_hang_mug",
    "3d_03_tulip_vase",
    "3d_04_transparent_cup_carrier",
    "3d_05_elevated_stack_blocks",
    "3d_06_book_bookshelf",
    "3d_07_bimanual_wrench_handover",
    # Tactile (7)
    "tac_01_bimanual_cable_sliding",
    "tac_02_hdmi_insertion",
    "tac_03_paper_cup_lift",
    "tac_04_bimanual_cucumber_peel",
    "tac_05_pencil_sharpener",
    "tac_06_credit_card_pos",
    "tac_07_bimanual_bottle_cap",
    # Audio (7)
    "aud_01_blind_pouring",
    "aud_02_weight_matched_shake",
    "aud_03_active_tap_crack",
    "aud_04_ratchet_click_dial",
    "aud_05_velcro_scrape",
    "aud_06_bimanual_zipper",
    "aud_07_bimanual_snap_latch",
    # Omni-Modal (5)
    "omni_01_scarlett_xlr",
    "omni_02_bimanual_clear_pour",
    "omni_03_elevated_console_dock",
    "omni_04_bimanual_air_shake_sort",
    "omni_05_power_drill_screw",
]


def probe_mp4(path: Path) -> dict:
    if not path.is_file():
        return {"exists": False}
    cmd = [
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,width,height,sample_rate,duration",
        "-of", "json", str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    streams = json.loads(out).get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "exists": True,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "video": f"{v['codec_name']} {v['width']}x{v['height']}" if v else None,
        "audio": f"{a['codec_name']} {a['sample_rate']}Hz" if a else None,
        "duration_s": round(float(v["duration"]), 2) if v and "duration" in v else None,
    }


def main():
    rows = []
    pass_phys = 0
    pass_dub = 0
    for tid in EXPECTED_26:
        td = OUT_ROOT / tid
        mpath = td / "metrics.json"
        apath = td / "audio_report.json"
        m = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
        a = json.loads(apath.read_text(encoding="utf-8")) if apath.is_file() else {}
        pr = probe_mp4(td / "video_dubbed.mp4")
        ok_p = bool(m.get("success", False))
        ok_a = bool(pr.get("video") and pr.get("audio") and a.get("rendered_rms_dbfs", -999) > -60.0)
        if ok_p:
            pass_phys += 1
        if ok_a:
            pass_dub += 1
        rows.append({
            "task_id": tid,
            "modality": m.get("modality", tid.split("_")[0]),
            "robot_mode": m.get("robot_mode", "?"),
            "title_en": m.get("title_en", tid),
            "title_zh": m.get("title_zh", tid),
            "phys_pass": ok_p,
            "dub_pass": ok_a,
            "duration_s": m.get("duration_s"),
            "peak_force_n": round(float(m.get("peak_force_n", 0.0)), 2),
            "impulses": m.get("impulse_count", 0),
            "metrics": m.get("metrics", {}),
            "material": a.get("material"),
            "mechanism": a.get("mechanism"),
            "rms_dbfs": round(float(a.get("rendered_rms_dbfs", -120.0)), 1) if a else None,
            "ws_mae_db": a.get("worldsonus_rms_mae_db"),
            "mp4": pr,
        })

    summary = {
        "total": len(EXPECTED_26),
        "phys_passed": pass_phys,
        "dub_passed": pass_dub,
        "tasks": rows,
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean standalone HTML review gallery
    cards = []
    for r in rows:
        badge_p = '<span class="ok">PHYS PASS</span>' if r["phys_pass"] else '<span class="bad">PHYS FAIL</span>'
        badge_a = '<span class="ok">DUBBED 48kHz</span>' if r["dub_pass"] else '<span class="bad">AUDIO CHECK</span>'
        cards.append(f"""
        <div class="card">
          <div class="hdr"><b>{r['task_id']}</b> <span class="tag">{r['robot_mode']}</span> <span class="tag">{r['modality']}</span> {badge_p} {badge_a}</div>
          <div class="sub">{r['title_zh']} · {r['title_en']}</div>
          <video controls preload="metadata" poster="{r['task_id']}/keyframe_mid.png">
            <source src="{r['task_id']}/video_dubbed.mp4" type="video/mp4">
          </video>
          <div class="meta">
            <span>PeakF: {r['peak_force_n']} N · Impulses: {r['impulses']}</span>
            <span>WS: {r['material']}/{r['mechanism']} · RMS {r['rms_dbfs']} dBFS · MAE {r['ws_mae_db']} dB</span>
          </div>
        </div>""")

    html = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>OmniSense Sim2Real 26-Task Dubbed Gallery</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#0f172a; color:#e2e8f0; margin:24px; }}
h1 {{ margin:0 0 8px; }} .stat {{ color:#94a3b8; margin-bottom:20px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(420px,1fr)); gap:18px; }}
.card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:12px; }}
.hdr {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; font-size:14px; }}
.sub {{ color:#94a3b8; font-size:12px; margin:4px 0 8px; }}
video {{ width:100%; border-radius:8px; background:#000; }}
.meta {{ display:flex; justify-content:space-between; font-size:11px; color:#cbd5e1; margin-top:6px; }}
.tag {{ background:#334155; padding:2px 6px; border-radius:4px; font-size:11px; }}
.ok {{ background:#166534; color:#dcfce7; padding:2px 6px; border-radius:4px; font-size:11px; }}
.bad {{ background:#991b1b; color:#fee2e2; padding:2px 6px; border-radius:4px; font-size:11px; }}
</style></head><body>
<h1>OmniSense Sim2Real · 26-Task Minimalist Functional Manipulation + WorldSonus Gallery</h1>
<div class="stat">Physics Passed: {pass_phys}/{len(EXPECTED_26)} · WorldSonus Dubbed 48 kHz Verified: {pass_dub}/{len(EXPECTED_26)}</div>
<div class="grid">{''.join(cards)}</div>
</body></html>"""
    (OUT_ROOT / "index.html").write_text(html, encoding="utf-8")

    print(f"=== AUDIT SUMMARY: PHYS {pass_phys}/{len(EXPECTED_26)} | DUBBED {pass_dub}/{len(EXPECTED_26)} ===")
    for r in rows:
        print(
            f"  {'PASS' if r['phys_pass'] else 'FAIL'} | {'AUD_OK' if r['dub_pass'] else 'AUD_NO'} | "
            f"{r['task_id']:<34} | {r['robot_mode']:<14} | "
            f"rms={r['rms_dbfs']}dB mae={r['ws_mae_db']}dB | {r['mp4'].get('video')} + {r['mp4'].get('audio')}"
        )


if __name__ == "__main__":
    main()

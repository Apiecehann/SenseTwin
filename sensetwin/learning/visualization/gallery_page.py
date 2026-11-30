"""Accessible, synchronized video gallery (docs/07-visualization §15)."""
import html
from pathlib import Path


def figure(entry, caption):
    parts = ["panel"] if "panel" in entry["files"] else list(entry["files"])
    labels = {"scene": "全景", "closeup": "抓取近景", "wrist": "腕部视角"}
    videos = []
    for index, part in enumerate(parts):
        src = html.escape(entry["files"][part], quote=True)
        poster = entry.get("posters", {}).get(part)
        poster_attr = f' poster="{html.escape(poster, quote=True)}"' if poster else ""
        label = html.escape(entry.get("view_labels", {}).get(part, labels.get(part, part)))
        controls = " controls" if index == 0 else ""
        videos.append(f'<div><span class="view-label">{label}</span>'
                      f'<video{controls} preload="metadata" playsinline src="{src}"{poster_attr}></video>'
                      f'<button type="button" data-expand>放大此视角</button> <a href="{src}" download>下载此视角</a></div>')
    outcome = entry["outcome"]
    status = {"success": "任务成功", "failed": "未在时限内完成", "error": "提前终止"}[outcome]
    seed = entry["seed"]
    title = f"Seed {seed}" if seed is not None else f"Episode {entry['episode']}"
    size = sum(entry["bytes"].get(part, 0) for part in parts)
    measured = f" · {size / 1e6:.2f} MB" if size else ""
    fps = entry.get("fps") or 30
    return f'''<figure id="{html.escape(entry['stem'], quote=True)}" class="{outcome}"
        data-outcome="{outcome}" data-seed="{seed}" data-fps="{fps}">
      <div class="trial-head"><strong>{title}</strong><span class="badge">{status}</span></div>
      <div class="views">{''.join(videos)}</div>
      <div class="transport">
        <button type="button" data-play>同步播放</button>
        <button type="button" data-start>开始</button><button type="button" data-step>下一帧</button>
        <input type="range" data-seek min="0" max="0" step="{1/fps}" value="0" aria-label="播放时间">
        <output aria-label="当前时间">0.00 s</output><button type="button" data-end>结果帧</button>
        <select data-rate aria-label="播放速度"><option value="0.5">0.5×</option>
          <option value="1" selected>1× 原速</option><option value="2">2×</option></select>
      </div><figcaption>{html.escape(caption)}{measured}</figcaption>
    </figure>'''


def page(index, outcomes, caption):
    counts = index["counts"]
    summary = ", ".join(f"{counts[outcome]} {outcome}" for outcome in outcomes)
    sections = []
    for outcome in outcomes:
        entries = [entry for entry in index["trials"] if entry["outcome"] == outcome]
        if entries:
            blocks = "\n".join(figure(entry, caption(entry)) for entry in entries)
            sections.append(f'<section id="{outcome}"><h2>{outcome} ({len(entries)})</h2>{blocks}</section>')
    note = html.escape(str(index.get("note") or ""))
    title = html.escape(str(index["title"]))
    style = Path(__file__).with_name("gallery.css").read_text(encoding="utf-8")
    script = Path(__file__).with_name("gallery.js").read_text(encoding="utf-8")
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
      <meta name="viewport" content="width=device-width,initial-scale=1">
      <title>{title}</title><style>{style}</style></head><body><main>
      <header><div class="kicker">OMNIVLA · TRAJECTORY GALLERY</div><h1>{title}</h1>
      <p class="note">{counts["trials"]} trial(s): {summary}</p><p class="note">{note}</p>
      <nav class="toolbar" aria-label="筛选轨迹">
        <button type="button" data-filter="all" aria-pressed="true">全部 {counts["trials"]}</button>
        <button type="button" data-filter="success" aria-pressed="false">成功 {counts["success"]}</button>
        <button type="button" data-filter="failed" aria-pressed="false">未完成 {counts["failed"]}</button>
        <button type="button" data-filter="error" aria-pressed="false">提前终止 {counts["error"]}</button>
        <input type="search" data-search placeholder="搜索 Seed" aria-label="按 Seed 搜索">
      </nav></header>{''.join(sections)}<p class="empty" data-empty hidden>没有匹配的轨迹。</p>
      </main><script type="module">{script}</script></body></html>'''

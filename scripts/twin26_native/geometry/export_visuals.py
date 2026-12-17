"""Build the three sensor assets from the local team's offline review3d viewers."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

EXPORT = Path(__file__).with_suffix(".js")
FOLDERS = {"D05": "D05/rose355/fullarm", "D07": "D07", "D08": "D08"}


def export(browser, report, code):
    viewer = report / "Twin26-Team-20261213/review3d" / FOLDERS[code]
    page = browser.new_page(viewport={"width": 800, "height": 560})
    page.route("https://**/*", lambda route: route.abort())
    page.route("http://**/*", lambda route: route.abort())
    try:
        page.goto((viewer / "index.html").as_uri(), wait_until="load")
        page.wait_for_function("window.ready === true", timeout=60000)
        info = page.evaluate(EXPORT.read_text(encoding="utf8"), code)
        size = info.pop("size")
        data = bytearray()
        for start in range(0, size, 1024 * 1024):
            chunk = page.evaluate("""async start => {
                const f = new FileReader();
                const done = new Promise((ok, fail) => {f.onload = ok; f.onerror = fail});
                f.readAsDataURL(new Blob([packed.subarray(start, start+1048576)]));
                await done;
                return f.result.split(",")[1];
            }""", start)
            data.extend(base64.b64decode(chunk, validate=True))
    finally:
        page.close()
    expected = sum(4 * t["width"] * t["height"] for t in info["textures"])
    expected += sum(4 * (d["vertices"] * 16 + d["indices"]) for d in info["draws"])
    if len(data) != size or len(gzip.decompress(data)) != expected or not info["textures"]:
        raise ValueError("Incomplete visual mesh export")
    content = json.dumps(info, sort_keys=True).encode() + b"\n" + data
    path = report / "Twin26-visuals" / (code + ".mesh.gz")
    path.parent.mkdir(exist_ok=True)
    if path.exists() and path.read_bytes() != content:
        raise FileExistsError(f"Different export already present at {path}")
    if not path.exists():
        path.write_bytes(content)
    print(code, info["meshes"], info["triangles"], size, hashlib.sha256(content).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--chrome", help="Local Chrome executable, defaults to Playwright Chromium")
    args = parser.parse_args()
    with sync_playwright() as pw:
        chrome = pw.chromium.launch(executable_path=args.chrome, headless=True,
                                    args=["--disable-background-networking", "--disable-sync",
                                          "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        for task in FOLDERS:
            export(chrome, args.report.resolve(), task)
        chrome.close()

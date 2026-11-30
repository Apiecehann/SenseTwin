"""Import selected local ambientCG maps for the audio tap task (assets §9)."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

MATERIALS = ("Metal027", "Wood001")
CHANNELS = ("Color", "NormalGL", "Roughness", "Metalness")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--source-root", type=Path, required=True, help="unpacked ambientCG MATERIAL/4K-PNG directory")
    parser.add_argument("--output-root", type=Path, default=Path("assets/models/audio-materials"), help="derived texture cache")
    parser.add_argument("--resolution", type=int, default=2048, help="maximum texture edge in pixels")
    args = parser.parse_args(argv)
    if args.resolution < 64 or args.resolution > 4096:
        parser.error("resolution must be between 64 and 4096")
    sources = []
    for material in MATERIALS:
        for channel in CHANNELS:
            path = args.source_root / material / f"{material}_4K-PNG_{channel}.png"
            if channel == "Metalness" and material == "Wood001":
                continue
            if not path.is_file():
                raise FileNotFoundError(path)
            sources.append((material, channel, path))
    if args.output_root.resolve().is_relative_to(args.source_root.resolve()):
        parser.error("output must be outside the source collection")
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {"resolution": args.resolution, "maps": []}
    for material, channel, path in sources:
        with Image.open(path) as source:
            image = source.convert("RGB" if channel in ("Color", "NormalGL") else "L")
            image.thumbnail((args.resolution, args.resolution), Image.Resampling.LANCZOS)
        if channel == "NormalGL":
            normals = np.asarray(image, dtype=np.float32) / 127.5 - 1
            normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
            image = Image.fromarray(np.rint((normals + 1) * 127.5).clip(0, 255).astype(np.uint8))
        output = args.output_root / f"{material}_{channel}.png"
        image.save(output)
        manifest["maps"].append(dict(material=material, channel=channel,
            source_file=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            output_file=output.name, output_sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
        print(output, flush=True)
    (args.output_root / "source.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

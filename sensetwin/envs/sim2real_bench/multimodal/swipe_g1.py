"""A separate T05 contact-asset trial. Compile the G1 sensing face before integrating the expert."""

import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

MESH_SHA = "3fd053c7046999bce2bbdfc21f9d0fbe09071e3a3d6246c4f682097c469b5b51"
PILOT = "g1-face"


def dimensions(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != MESH_SHA:
        raise ValueError("Unknown G1 mesh")
    with np.load(path, allow_pickle=False) as a:
        top = a["node"][a["top_nodes"].astype(int)]
    if top.shape != (700, 3) or not np.all(top[:, 2] == 0):
        raise ValueError("Invalid G1 surface")
    return np.ptp(top, axis=0)[:2] * 0.001


def resize(xml, dims):
    """Match only the two contact boxes per pad. Keep the original centre and thickness."""
    w = ET.fromstring(xml)
    before = []
    for key, ids in (("left", (17, 18)), ("right", (24, 25))):
        body = w.find(f".//body[@name='{key}_pad']")
        if body is None or body.find("inertial") is None:
            raise ValueError("Expected explicit finger inertia")
        for j, num in enumerate(ids):
            g = body.find(f"geom[@name='g{num}_{key}_pad{j+1}']")
            if g is None or g.get("type") != "box":
                raise ValueError("Missing FR3 pad box")
            size = np.fromstring(g.get("size"), sep=" ")
            pos = np.fromstring(g.get("pos"), sep=" ")
            if not np.allclose(size, [0.011, 0.004, 0.009375], rtol=0, atol=1e-8) or not np.allclose(
                pos, [0, -0.0026, 0.01875 + (1 if j == 0 else -1) * 0.009375], rtol=0, atol=1e-8
            ):
                raise ValueError("Unexpected FR3 pad dimensions")
            before.append(dict(g.attrib))
            size[[0, 2]] = [dims[0] / 2, dims[1] / 4]
            pos[2] = 0.01875 + (1 if j == 0 else -1) * dims[1] / 4
            g.set("size", " ".join("%.15g" % x for x in size))
            g.set("pos", " ".join("%.15g" % x for x in pos))
    return ET.tostring(w, encoding="unicode"), before


def run(mode, case, path, dest=None):
    import batch as b
    import feedback as f

    if case != 0 or b.mj.__version__ != "3.12.0" or np.__version__ != "1.26.4":
        raise ValueError("Expected current T05 regular case 0 runtime")
    dims = dimensions(Path(os.environ["SENSETWIN_OPTICS_ROOT"]) / "g1-ws.npz")
    manifest = {}

    class Active(f.Swipe):
        def scene_xml(self, code, par):
            native = super().scene_xml(code, par)
            adapted, orig = resize(native, dims)
            manifest.update(
                native_xml_sha256=hashlib.sha256(native.encode()).hexdigest(),
                adapted_xml_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
                original_boxes=orig,
                width_length_mm=(dims * 1000).tolist(),
                mesh_sha256=MESH_SHA,
                worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                pad_pilot=PILOT,
                case=case,
                version="layout-v3",
                solver=b.mj.__version__,
            )
            return adapted

    with patch.object(f, "Swipe", Active), patch.object(b, "Swipe", Active):
        if mode == "simulate":
            cfg = next(b.design("regular"))
            result = b.call((cfg, "touch", path))
            (path / "metrics.json").write_text(json.dumps(result, allow_nan=False, indent=2))
            (path / "pad_asset.json").write_text(json.dumps(manifest, allow_nan=False, indent=2))
        elif mode == "T05":
            from swipe import capture

            capture("T05", case, path, dest)
            if manifest != json.loads((path.parents[1] / "pad_asset.json").read_bytes()):
                raise ValueError("T05 asset changed between control and rendering")
        else:
            raise ValueError("Unknown T05 G1 operation")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), *map(Path, sys.argv[3:]))

"""A contained tilt must conserve liquid before a transfer can be trusted."""
from pathlib import Path
import gzip
import json
import os
import struct
import subprocess

import numpy as np
import pytest

from tools.refine_liquid import parser
from deps.pins import BLENDER_LIQUID_MIN_VERSION


def _mesh(path):
    with gzip.open(path, "rb") as stream:
        count = struct.unpack("<i", stream.read(4))[0]
        vertices = np.frombuffer(stream.read(count * 12), dtype="<f4").reshape(-1, 3).astype(float)
        normals = struct.unpack("<i", stream.read(4))[0]
        stream.read(normals * 12)
        triangles = struct.unpack("<i", stream.read(4))[0]
        faces = np.frombuffer(stream.read(triangles * 12), dtype="<i4").reshape(-1, 3)
    return vertices, faces


@pytest.mark.slow
def test_native_contained_tilt_preserves_volume_and_walls(tmp_path):
    executable = os.environ.get("OSL_TEST_BLENDER")
    if not executable:
        pytest.skip("Set OSL_TEST_BLENDER to run the native liquid regression")
    executable = Path(executable).resolve()
    assert executable.is_file(), executable
    root = Path(__file__).resolve().parents[2]
    frames = 210
    angle = np.clip((np.arange(frames) - 30) / 150, 0, 1) * 0.8
    poses = np.zeros((frames, 1, 7), dtype=np.float64)
    poses[:, 0, :3] = (.45, -.17, .09)
    poses[:, 0, 3] = np.sin(angle / 2)
    poses[:, 0, 6] = np.cos(angle / 2)
    # Even the outside of the tilted cup clears the table by over 2 cm.
    assert (.09 - .043 * np.cos(angle) - .031 * np.sin(angle)).min() > .02
    labels = np.array(["/World/envs/env_0/AudioSpecimen"])
    np.savez_compressed(tmp_path / "rigid.npz", poses=poses, labels=labels)
    job = dict(task="slosh", frames=frames, fps=30, funnel_panels=[],
               voxel_mm=parser().get_default("voxel_mm"),
               blender_min_version=BLENDER_LIQUID_MIN_VERSION, source_recording_sha256="synthetic",
               note="Contained tilt regression; no original trial outcome")
    (tmp_path / "job.json").write_text(json.dumps(job))
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "8"
    libraries = executable.parent / "lib"
    if libraries.is_dir():
        env["LD_LIBRARY_PATH"] = str(libraries) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    log = tmp_path / "blender.log"
    with log.open("w") as output:
        result = subprocess.run(
            [str(executable), "-b", "-t", "8", "--python-exit-code", "1", "--python",
             str(root / "deps/liquid_reference_blender.py"), "--",
             str(tmp_path / "job.json"), "simulate"],
            cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=900,
        )
    assert result.returncode == 0, log.read_text(errors="replace")[-5000:]
    metadata = json.loads((tmp_path / "liquid.json").read_text())
    lo, hi = np.array(metadata["domain_min_m"]), np.array(metadata["domain_max_m"])
    scale = max(hi - lo)
    paths = sorted((tmp_path / "fluid-cache/mesh").glob("fluid_mesh_*.bobj.gz"))
    assert len(paths) == frames
    volumes, side, floor = [], [], []
    for index, path in enumerate(paths):
        vertices, faces = _mesh(path)
        assert len(vertices) > 0 and np.isfinite(vertices).all()
        a, b, c = (vertices[faces[:, i]] for i in range(3))
        volumes.append(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6) * scale**3)
        world = vertices * scale + (lo + hi) / 2
        c, s = np.cos(angle[index]), np.sin(angle[index])
        rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        local = (world - poses[index, 0, :3]) @ rotation
        side.append(np.maximum(abs(local[:, :2]) - .025, 0).max())
        floor.append(max(0, -.037 - local[:, 2].min()))
    assert min(volumes) / volumes[0] > .9
    assert max(volumes) / volumes[0] < 1.1
    assert max(side) < .001 and max(floor) < .001
    with gzip.open(tmp_path / "fluid-cache/data/pp_0001.uni", "rb") as stream:
        header = stream.read(8)
    assert struct.unpack("<i", header[4:8])[0] > 10000

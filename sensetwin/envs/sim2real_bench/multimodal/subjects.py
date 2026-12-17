"""Shared RGB and axial depth from the locked review3d meshes on headless EGL."""

import base64
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from OpenGL import GL as gl
from OpenGL.GL.shaders import compileProgram, compileShader

from lab import lab_visuals
from rig import look_at
from studio import compose

SIZE, SHADOW = 224, 1536
NEAR, FAR = 0.005, 5.0


def studio_boxes(model, link):
    """Use the existing lab perimeter, floor and table, without physics proxies."""
    scene = mj.MjvScene(model, maxgeom=32)
    lab_visuals(scene)
    vertices, indices = [], []
    for k in range(scene.ngeom):
        box = scene.geoms[k]
        for axis in range(3):
            for sign in (-1, 1):
                normal = np.eye(3)[axis] * sign
                u, v = np.roll(normal, 1), np.roll(np.eye(3)[axis], 2)
                start = len(vertices)
                for d in (normal-u-v, normal+u-v, normal+u+v, normal-u+v):
                    p = box.pos + d * box.size
                    vertices.append([*p, *normal, *(box.rgba[:3] ** 2.2), 0, 0, 1, 0, 0, 0, link])
                indices.extend(start + np.array([0, 1, 2, 0, 2, 3]))
    return np.array(vertices, "f"), np.array(indices, "u4")


def texture(width, height, internal, fmt, dtype, data=None, repeat=False):
    tex = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, internal, width, height, 0, fmt, dtype, data)
    for axis in (gl.GL_TEXTURE_WRAP_S, gl.GL_TEXTURE_WRAP_T):
        gl.glTexParameteri(gl.GL_TEXTURE_2D, axis, gl.GL_REPEAT if repeat else gl.GL_CLAMP_TO_EDGE)
    filt = gl.GL_LINEAR
    if data is not None:
        gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
        filt = gl.GL_LINEAR_MIPMAP_LINEAR
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, filt)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
    return tex


def framebuffer(size, shadow=False):
    fbo = gl.glGenFramebuffers(1)
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo)
    depth = texture(size, size, gl.GL_DEPTH_COMPONENT32F, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT)
    gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, depth, 0)
    if shadow:
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_COMPARE_MODE, gl.GL_COMPARE_REF_TO_TEXTURE)
        gl.glDrawBuffer(gl.GL_NONE)
        gl.glReadBuffer(gl.GL_NONE)
    else:
        color = texture(size, size, gl.GL_RGBA8, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, color, 0)
    if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError("Incomplete RGB-D or shadow framebuffer")
    return fbo, depth


def mesh(vertices, indices, double=False, color=0, normal=0):
    vao = gl.glGenVertexArrays(1)
    gl.glBindVertexArray(vao)
    for target, array in ((gl.GL_ARRAY_BUFFER, vertices), (gl.GL_ELEMENT_ARRAY_BUFFER, indices)):
        gl.glBindBuffer(target, gl.glGenBuffers(1))
        gl.glBufferData(target, array.nbytes, array, gl.GL_STATIC_DRAW)
    offset = 0
    for slot, count in enumerate((3, 3, 3, 2, 4, 1)):
        gl.glEnableVertexAttribArray(slot)
        gl.glVertexAttribPointer(slot, count, gl.GL_FLOAT, False, 64, gl.ctypes.c_void_p(offset))
        offset += count * 4
    return vao, len(indices), double, color, normal


def upload(raw, info):
    buf = memoryview(gzip.decompress(raw))
    offset = 0

    def take(dtype, n):
        nonlocal offset
        a = np.frombuffer(buf, dtype, n, offset)
        offset += a.nbytes
        return a

    textures = {-1: 0}
    for i, spec in enumerate(info["textures"]):
        w, h = spec["width"], spec["height"]
        internal = gl.GL_SRGB8_ALPHA8 if any(d["color"] == i for d in info["draws"]) else gl.GL_RGBA8
        textures[i] = texture(w, h, internal, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE,
                              take("u1", w*h*4), spec["repeat"])
    draws = []
    for d in info["draws"]:
        v = take("<f4", d["vertices"] * 16).reshape(-1, 16)
        i = take("<u4", d["indices"])
        if not np.isfinite(v).all() or i.max() >= len(v) or v[:, 15].max() >= len(info["names"]):
            raise ValueError("Invalid visual vertex data")
        draws.append(mesh(v, i, d["double"], textures[d["color"]], textures[d["normal"]]))
    if offset != len(buf):
        raise ValueError("Unexpected trailing geometry")
    return draws


def matrices(code, names, track, model, transform):
    if code == "D05":
        # The team's Panda visual fingers use the hand frame and local pivots.
        raw = base64.b64decode(track["matrices"], validate=True)
        a = np.frombuffer(raw, "<f4").reshape(len(track["wrist"]), len(names), 4, 4).swapaxes(-1, -2)
        if not np.isfinite(a).all() or not np.allclose(a[:, :, 3], [0, 0, 0, 1]):
            raise ValueError("Invalid D05 visual transforms")
        vase, rose = names.index("vase"), names.index("A")

        def panda(i, state):
            for link, body in ((vase, "Vase"), (rose, "RoseA")):
                if not np.allclose(a[i, link, :3, 3], state.body(body).xpos, atol=1e-7, rtol=0):
                    raise ValueError(f"D05 visual pose drift at frame {i}")
            return a[i]
        return panda

    ids, geoms = {}, {}
    for j, name in enumerate(names):
        if name.startswith("geom:"):
            geoms[j] = model.geom(name[5:]).id
        else:
            ids[j] = model.body(name).id
    links, bodies = list(ids), list(ids.values())
    poses = np.repeat(np.eye(4)[None], len(names), axis=0)
    props = {names.index(name): np.asarray(values) for name, values in track["frames"].items()}

    def piper(i, state):
        poses[links, :3, 3] = state.xpos[bodies]
        poses[links, :3, :3] = state.xmat[bodies].reshape(-1, 3, 3)
        for j, geom in geoms.items():
            poses[j, :3, 3] = state.geom_xpos[geom]
            poses[j, :3, :3] = state.geom_xmat[geom].reshape(3, 3)
        for j, frames in props.items():
            if not np.allclose(poses[j, :3, 3], frames[i, :3] / 1000, rtol=0, atol=1e-7):
                raise ValueError(f"{code} visual pose drift at frame {i} on {names[j]}")
        return transform @ poses

    return piper


class SubjectRenderer:
    def __init__(self, asset, code, model, track, transform):
        content = asset.read_bytes()
        header, raw = content.split(b"\n", 1)
        info = json.loads(header)
        names = info["names"]
        if info["code"] != code or len(names) >= 32 or not info["textures"]:
            raise ValueError("Wrong or incomplete visual asset")
        self.info = dict(visual_sha256=hashlib.sha256(content).hexdigest(),
                         meshes=info["meshes"], triangles=info["triangles"],
                         maps=len(info["textures"]), colored_vertices=info["colored"])
        self.poses = matrices(code, names, track, model, transform)
        self.transforms = np.repeat(np.eye(4, dtype="f")[None], len(names)+1, axis=0)
        self.draws = upload(raw, info)
        self.room = mesh(*studio_boxes(model, len(names)))
        self.camera, _ = framebuffer(SIZE)
        self.shadow, shadow_z = framebuffer(SHADOW, shadow=True)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        gl.glActiveTexture(gl.GL_TEXTURE2)
        gl.glBindTexture(gl.GL_TEXTURE_2D, shadow_z)
        gl.glEnable(gl.GL_DEPTH_TEST)
        vertex = Path(__file__).with_suffix(".vert").read_text()
        fragment = Path(__file__).with_suffix(".frag").read_text()
        self.program = compileProgram(compileShader(vertex, gl.GL_VERTEX_SHADER),
                                      compileShader(fragment, gl.GL_FRAGMENT_SHADER), validate=False)
        self.depth = compileProgram(compileShader(vertex, gl.GL_VERTEX_SHADER),
                                    compileShader("#version 330 core\nvoid main(){}", gl.GL_FRAGMENT_SHADER))
        gl.glUseProgram(self.program)
        for unit, name in enumerate(("albedo", "detail", "shadowMap")):
            gl.glUniform1i(gl.glGetUniformLocation(self.program, name), unit)
        self.flags = [gl.glGetUniformLocation(self.program, name) for name in ("textured", "mapped")]
        light = look_at([.25, -.71, 1.42], [.36, 0, .08], [0, 0, 1])
        ortho = np.diag([1/.93, 1/.93, -2/3, 1])
        ortho[2, 3] = -3.1/3
        self.light = ortho @ np.linalg.inv(light)
        self.matrix(self.program, "light", self.light)

    @staticmethod
    def matrix(program, name, value):
        gl.glUniformMatrix4fv(gl.glGetUniformLocation(program, name), value.size//16,
                              True, np.ascontiguousarray(value, dtype="f"))

    def draw(self, program, projection, shadow=False):
        gl.glUseProgram(program)
        self.matrix(program, "pose", self.transforms)
        self.matrix(program, "projection", projection)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        for vao, count, double, color, normal in self.draws if shadow else [*self.draws, self.room]:
            (gl.glDisable if double else gl.glEnable)(gl.GL_CULL_FACE)
            if not shadow:
                for unit, tex in enumerate((color, normal)):
                    gl.glActiveTexture(gl.GL_TEXTURE0+unit)
                    gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
                    gl.glUniform1i(self.flags[unit], int(bool(tex)))
            gl.glBindVertexArray(vao)
            gl.glDrawElements(gl.GL_TRIANGLES, count, gl.GL_UNSIGNED_INT, None)

    def capture(self, i, state, cameras, fov):
        self.transforms[:-1] = self.poses(i, state)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.shadow)
        gl.glViewport(0, 0, SHADOW, SHADOW)
        self.draw(self.depth, self.light, shadow=True)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.camera)
        gl.glViewport(0, 0, SIZE, SIZE)
        return [self.view(cam, angle) for cam, angle in zip(cameras, fov, strict=True)]

    def view(self, camera, angle):
        f = 1 / np.tan(np.deg2rad(angle / 2))
        proj = np.diag([f, f, -(FAR+NEAR)/(FAR-NEAR), 0.])
        proj[2, 3], proj[3, 2] = -2*FAR*NEAR/(FAR-NEAR), -1.
        gl.glUseProgram(self.program)
        gl.glUniform3fv(gl.glGetUniformLocation(self.program, "eye"), 1, camera[:3, 3].astype("f"))
        self.draw(self.program, proj @ np.linalg.inv(camera))
        # Colour and depth come from the very same single-sample visibility test.
        rgba = np.empty((SIZE, SIZE, 4), "u1")
        depth = np.empty((SIZE, SIZE), "f")
        gl.glReadPixels(0, 0, SIZE, SIZE, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, rgba)
        gl.glReadPixels(0, 0, SIZE, SIZE, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, depth)
        image = rgba[::-1, :, :3].copy()
        z = NEAR * FAR / (FAR - depth[::-1].astype(float) * (FAR - NEAR))
        # The felt height field replaces only nearer table pixels. Apply the
        # key light shadow received by the supporting plane just below it.
        full = compose(image, z, camera, angle, NEAR, FAR)
        cloth = full < z
        image[cloth] = np.rint(image[cloth] * (rgba[::-1, :, 3][cloth, None] / 255))
        valid = (full > NEAR) & (full < FAR * .999)
        return image, np.rint(np.where(valid, full, 0) * 1000).astype("u2")


@contextmanager
def render_subjects(asset, code, model, track, transform):
    context = mj.GLContext(SIZE, SIZE)
    try:
        context.make_current()
        yield SubjectRenderer(asset, code, model, track, transform)
    finally:
        context.free()

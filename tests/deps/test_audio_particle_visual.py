"""Audio geometry inherits the camera's environment visibility partition."""

from types import SimpleNamespace as NS
import numpy as np
from pxr import Usd, UsdGeom, Sdf
from deps.audio_particle_visual import ParticleMeshVisual


def test_particle_mesh_inherits_environment_partition():
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    UsdGeom.PrimvarsAPI(root).CreatePrimvar(
        "omni:scenePartition", Sdf.ValueTypeNames.Token
    ).Set("env_0")
    backend = NS(_stage=stage, invalidate_stage=lambda: None)
    env = NS(
        scene=NS(sim=NS(render_context=NS(_renderer_entries=[("ovrtx", backend)])))
    )
    mesh = ParticleMeshVisual(
        env,
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        np.array([[0, 1, 2]], dtype=np.int32),
    )
    partition = UsdGeom.PrimvarsAPI(mesh.mesh.GetPrim()).FindPrimvarWithInheritance(
        "omni:scenePartition"
    )
    assert partition and partition.Get() == "env_0"


def test_reload_keeps_current_vertices_and_releases_the_old_binding():
    stage = Usd.Stage.CreateInMemory()
    bindings = []

    class Binding:
        def __init__(self):
            self.released = False
            self.points = None

        def write(self, arrays):
            assert not self.released
            self.points = arrays[0].copy()

        def unbind(self):
            self.released = True

    def bind(*args, **kwargs):
        value = Binding()
        bindings.append(value)
        return value

    backend = NS(
        _stage=stage,
        invalidate_stage=lambda: None,
        _renderer=NS(bind_array_attribute=bind),
        _stage_dirty=False,
        _loaded=True,
    )
    env = NS(
        scene=NS(sim=NS(render_context=NS(_renderer_entries=[("ovrtx", backend)])))
    )
    initial = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    mesh = ParticleMeshVisual(env, initial, np.array([[0, 1, 2]], dtype=np.int32))
    mesh.bind()
    backend._stage_dirty = True
    mesh.update(initial + 1)
    assert bindings[0].released
    np.testing.assert_array_equal(
        np.asarray(mesh.mesh.GetPointsAttr().Get()), initial + 1
    )
    backend._renderer = NS(bind_array_attribute=bind)
    backend._stage_dirty = False
    mesh.update(initial + 2)
    np.testing.assert_array_equal(bindings[-1].points, initial + 2)
    mesh.close()
    assert bindings[-1].released

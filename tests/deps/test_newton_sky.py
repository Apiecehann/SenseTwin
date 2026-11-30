"""The sky ball: what shape it is, and what the builder is told about it.

The ball is the one surface in this stack whose *geometry* is a decision rather than an asset: a ray that hits nothing
writes a flat colour baked into the tracer's kernel, so a background has to be a textured mesh the camera stands
inside, and four properties of that mesh decide whether it works at all. Three of them fail **silently** — a ball wound
for viewing from outside is culled from within and the frame keeps the flat miss colour, a ball with its own normals
comes out as a dark lit dome instead of a map, and a ball added to a world other than the global one is drawn by one
environment and not the others. So each is pinned here, on the mesh and on a stub builder, with no GPU and no scene:

* the winding normals point **inward** (``reverse_winding``), which is what the tracer's backface test wants from
  inside;
* every vertex normal is the **same** direction, because that is what turns the ball's shading into one number per
  channel — the number :func:`hardware.sensors.appearance.write_sky` cancels;
* the poles are on **Z** and the map's first row is at the **top** pole, so a Z-up scene needs no shape rotation and
  the environment lands upright;
* the shape is added **non-colliding**, **static**, in the **global** world, under :data:`SKY_LABEL`.

The last two tests are the refusals: a ball that does not enclose the scene it is meant to wrap, and a shape the builder
recorded as belonging to a world.
"""

from __future__ import annotations

import numpy as np
import pytest

import deps
from deps.newton_sky import (
    SKY_LABEL,
    add_sky,
    bind_sky,
    scene_bounds,
    sky_mesh,
    sky_shape_indices,
)

SEGMENTS = 8
"""Latitude bands for the test ball [-]. Small, because every property under test is topological."""

RADIUS = 50.0
"""Test radius [m]; far past the two-body scene :func:`_builder` builds."""


class _Builder:
    """A stand-in for ``newton.ModelBuilder`` carrying only what adding a ball reads.

    ``body_q`` is a list of ``(x, y, z, qx, qy, qz, qw)`` transforms, as the real builder holds: the bounds helper reads
    the first three entries of each, and nothing else about a body matters here.
    """

    def __init__(self, bodies: tuple[tuple[float, float, float], ...] = ((-1.0, 0.0, 0.0), (1.0, 0.0, 0.5))):
        self.body_q = [(x, y, z, 0.0, 0.0, 0.0, 1.0) for x, y, z in bodies]
        self.body_count = len(self.body_q)
        self.shape_label: list[str] = []
        self.shape_world: list[int] = []
        self.added: list[dict] = []

    def add_shape(self, **kwargs) -> int:
        """Records the callers's arguments, mimics the real append of a global shape, and returns the new index."""
        self.added.append(kwargs)
        index = len(self.shape_label)
        self.shape_label.append(str(kwargs.get("label")))
        self.shape_world.append(-1)
        return index


def _scene() -> _Builder:
    """A two-body builder, which is all the bounds helper needs."""
    return _Builder()


# --------------------------------------------------------------------------- the mesh


def test_the_winding_is_inward_so_the_tracer_sees_it_from_inside():
    """The tracer culls against the *winding* normal, so a ball wound for an outside view is invisible from within.

    ``enable_backface_culling`` is true in this stack and the test is ``dot(ray_direction, query.normal) < 0``, where
    ``query.normal`` is ``cross(b - a, c - a)`` and is never flipped towards the ray. A ball whose triangles face
    outward therefore fails its own culling test for a camera inside it: the frame keeps the flat miss colour and
    nothing about the render says why.
    """
    mesh = sky_mesh(RADIUS, segments=SEGMENTS)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.indices).reshape(-1, 3)
    sampled = inward = 0
    for triangle in triangles:
        a, b, c = vertices[triangle]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1.0e-6:
            continue  # the degenerate fan at each pole, which no ray can intersect (zero area, zero determinant)
        sampled += 1
        inward += int(np.dot(normal, (a + b + c) / 3.0) < 0.0)
    assert sampled > 0
    assert inward == sampled, f"{sampled - inward} of {sampled} triangles are wound to face outward"


def test_every_vertex_normal_is_one_direction():
    """The pinned normal is the whole reason a map draws as itself rather than as a lit dome.

    An unpinned ball's normals point along the ray, so the tracer multiplies the map by a factor that runs from about
    0.05 looking down to about 0.78 looking up. Pinning collapses that to one number per channel, which the ball's
    colour row can then be the reciprocal of.
    """
    mesh = sky_mesh(RADIUS, segments=SEGMENTS)
    normals = np.asarray(mesh.normals, dtype=np.float64)
    assert normals.shape == (len(mesh.vertices), 3)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0), "a shading normal is not a unit vector"
    unique = np.unique(normals.round(6), axis=0)
    assert unique.shape[0] == 1, f"the ball carries {unique.shape[0]} distinct normals"
    assert np.allclose(unique[0], (0.0, 0.0, 1.0)), "the pinned normal is not the world's up"


def test_the_poles_are_on_z_and_the_map_starts_at_the_top():
    """Z-up is this scene's axis, and the tracer flips v: the pole Newton generates first is the one that must be down.

    The tracer samples ``flip_v(uv)``, so a vertex with ``v = 1`` lands on the map's *first* row. Newton's sphere puts
    ``v = 0`` at the pole it generates first, so that pole has to be moved onto ``-Z`` for the image's top row to land
    at the zenith. Getting this backwards draws the environment upside down, which reads as "the map is odd" rather than
    as a bug.
    """
    mesh = sky_mesh(RADIUS, segments=SEGMENTS)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    uvs = np.asarray(mesh.uvs, dtype=np.float64)
    on_axis = np.isclose(vertices[:, :2], 0.0, atol=1.0e-4).all(axis=1)
    assert int(on_axis.sum()) >= 2, "no vertex is on the axis, so there is no pole"
    top = int(np.argmax(vertices[:, 2]))
    bottom = int(np.argmin(vertices[:, 2]))
    assert vertices[top, 2] == pytest.approx(RADIUS, rel=1e-4)
    assert vertices[bottom, 2] == pytest.approx(-RADIUS, rel=1e-4)
    assert uvs[top, 1] == pytest.approx(1.0), "the top pole must carry v = 1, which the tracer's flip maps to row 0"
    assert uvs[bottom, 1] == pytest.approx(0.0)


def test_the_uvs_are_equirectangular():
    """An environment map is equirectangular, so both axes have to run over the whole image exactly once."""
    mesh = sky_mesh(RADIUS, segments=SEGMENTS)
    uvs = np.asarray(mesh.uvs, dtype=np.float64)
    assert uvs[:, 0].min() == pytest.approx(0.0) and uvs[:, 0].max() == pytest.approx(1.0)
    assert uvs[:, 1].min() == pytest.approx(0.0) and uvs[:, 1].max() == pytest.approx(1.0)


def test_the_ball_is_a_map_carrier():
    """The renderer builds ``mesh_data`` from a mesh that has UVs or normals, and the texture table indexes that."""
    mesh = sky_mesh(RADIUS, segments=SEGMENTS)
    assert mesh.uvs is not None and len(mesh.uvs) == len(mesh.vertices)
    mesh_with_map = sky_mesh(RADIUS, segments=SEGMENTS, image="envmap.jpg")
    assert mesh_with_map.texture == "envmap.jpg", "the map is bound when the ball is built, not written per episode"


@pytest.mark.parametrize(("radius", "segments", "match"), [
    (0.0, SEGMENTS, "positive radius"),
    (-1.0, SEGMENTS, "positive radius"),
    (RADIUS, 3, "latitude bands"),
])
def test_a_ball_outside_its_domain_is_refused(radius, segments, match):
    """A ball of no size and a ball of three bands are statements no map can be drawn with."""
    with pytest.raises(ValueError, match=match):
        sky_mesh(radius, segments=segments)


# --------------------------------------------------------------------------- bounds


def test_the_bounds_are_the_bounding_box_of_the_bodies():
    """The ball is centred on the scene's own bodies and its smallest useful radius comes from the same box."""
    centre, reach = scene_bounds(_Builder(((-1.0, 0.0, 0.0), (1.0, 0.0, 0.5))))
    assert centre == pytest.approx((0.0, 0.0, 0.25))
    assert reach == pytest.approx(np.linalg.norm((1.0, 0.0, 0.25)))


def test_a_builder_with_no_bodies_bounds_to_the_origin():
    """A scene with no body has no reach, and the ball then stands at the origin rather than dividing by nothing."""
    assert scene_bounds(_Builder(())) == ((0.0, 0.0, 0.0), 0.0)


# --------------------------------------------------------------------------- what the builder is told


def test_the_ball_is_added_non_colliding_and_static():
    """A sky is in every frame and in no contact: ``VISIBLE`` without the two collision flags, on no body at all."""
    builder = _scene()
    index = add_sky(builder, radius=RADIUS, segments=SEGMENTS)
    added = builder.added[index]
    assert added["body"] == -1, "a ball belongs to no body; it is the scene's, not an object's"
    assert added["is_static"] is True
    config = added["cfg"]
    assert config.is_visible is True
    assert config.has_shape_collision is False
    assert config.has_particle_collision is False
    assert added["label"] == SKY_LABEL
    assert added["src"].texture is None, "no map stated is a flat sky, not a missing one"


def test_the_ball_lands_in_the_global_world():
    """The renderer's BVH groups shapes by world and tests the global group for every world's rays.

    A ball recorded against a world index would be tested for that world's rays alone, so one environment would draw the
    sky and the rest would keep the tracer's flat background — with nothing in the frame to say which is wrong.
    """
    builder = _scene()
    index = add_sky(builder, radius=RADIUS, segments=SEGMENTS)
    assert builder.shape_world[index] == -1
    assert builder.shape_label[index] == SKY_LABEL


def test_a_ball_that_recorded_a_world_is_refused():
    """The check on the global world, from the failing side: a builder that tags the shape must not pass silently."""

    class _Tagged(_Builder):
        def add_shape(self, **kwargs) -> int:
            index = super().add_shape(**kwargs)
            self.shape_world[index] = 1
            return index

    with pytest.raises(RuntimeError, match="global world"):
        add_sky(_Tagged(), radius=RADIUS, segments=SEGMENTS)


def test_a_ball_that_does_not_enclose_the_scene_is_refused():
    """A ball inside the scene is not a sky: a ray that leaves it is a miss, so it would cut through the scene."""
    with pytest.raises(ValueError, match="does not enclose"):
        add_sky(_scene(), radius=0.2, segments=SEGMENTS)


# --------------------------------------------------------------------------- registration


def test_bind_sky_fires_once_and_removes_itself(monkeypatch):
    """Callbacks live on the physics class, and this stack builds more than one environment per process.

    A permanent registration would wrap the first environment's scene and leave every later one carrying a ball sized
    and centred for that scene.
    """
    manager = deps.NewtonManager
    builder = _scene()
    monkeypatch.setattr(manager, "_builder", builder, raising=False)
    before = len(manager._callbacks)
    handle = bind_sky(radius=RADIUS, segments=SEGMENTS)
    try:
        assert len(manager._callbacks) == before + 1
        manager.dispatch_event(deps.PhysicsEvent.MODEL_INIT)
        assert handle.id not in manager._callbacks, "the callback must not survive its own event"
    finally:
        manager.deregister_callback(handle)
    assert len(builder.added) == 1, "the event is what adds the ball"

    later = _scene()
    monkeypatch.setattr(manager, "_builder", later, raising=False)
    manager.dispatch_event(deps.PhysicsEvent.MODEL_INIT)
    assert not later.added, "a later scene must not inherit the first one's sky"


def test_sky_shape_indices_reads_the_finalized_model(monkeypatch):
    """The read-back that turns "a callback was registered" into "the model the solver was handed has a sky"."""

    class _Model:
        shape_label = ["/World/envs/env_0/Table", "Sky", "/World/envs/env_1/Cup_yellow"]

    monkeypatch.setattr(deps.NewtonManager, "get_model", classmethod(lambda cls: _Model()))
    assert sky_shape_indices() == [1]


def test_sky_shape_indices_refuses_a_missing_model(monkeypatch):
    """An empty list and "there is no model" are different answers and must not be conflated."""
    monkeypatch.setattr(deps.NewtonManager, "get_model", classmethod(lambda cls: None))
    with pytest.raises(RuntimeError, match="no finalized model"):
        sky_shape_indices()

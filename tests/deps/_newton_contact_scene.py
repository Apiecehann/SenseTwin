"""The stub builder and the one scene the split ``newton_contact`` tests share.

``tests/deps/test_newton_contact.py`` and the files beside it are one subject split by file, and each of them
states the same four interesting shapes the same way. Here are the fake ``ModelBuilder`` and the objects it
carries, the ``_scene()`` that shapes them like the move-cup scene, and the ``installed`` fixture that puts a
builder on the manager for one test. A module beside the tests rather than a ``conftest.py`` fixture, because
all of it is moved verbatim from ``tests/deps/test_newton_contact.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

import deps
from deps.newton_contact import CONDIM_ATTRIBUTE


COLLIDE_SHAPES = int(deps.ShapeFlags.COLLIDE_SHAPES)
"""The flag the selection requires. A visual mesh carries ``VISIBLE`` and nothing else."""

VISIBLE = int(deps.ShapeFlags.VISIBLE)
HYDROELASTIC = int(deps.ShapeFlags.HYDROELASTIC)

BOX = int(deps.GeoType.BOX)
CONVEX_MESH = int(deps.GeoType.CONVEX_MESH)
MESH = int(deps.GeoType.MESH)


class _Mesh:
    """A stand-in for ``newton.Mesh`` that records its SDF cooks."""

    def __init__(self, vertices: np.ndarray | None = None) -> None:
        """Builds a mesh with no SDF.

        Args:
            vertices: ``(n, 3)`` vertices [m]. Defaults to three points, which is all a scale bake needs.
        """
        self.vertices = np.zeros((3, 3), dtype=np.float32) if vertices is None else np.asarray(vertices, np.float32)
        self.sdf = None
        self.cooks: list[dict[str, object]] = []
        self.baked_from: _Mesh | None = None

    def copy(self, vertices: np.ndarray | None = None, recompute_inertia: bool = False) -> _Mesh:
        """Copies the mesh, as Newton's ``Mesh.copy`` does.

        Args:
            vertices: Replacement vertices [m].
            recompute_inertia: Unused; present because the caller passes it.

        Returns:
            The copy, remembering where it came from so a test can trace the bake.
        """
        clone = _Mesh(vertices=vertices)
        clone.baked_from = self
        return clone

    def build_sdf(self, **kwargs: object) -> None:
        """Records a cook, and refuses a second one exactly as Newton does.

        Args:
            **kwargs: The SDF parameters.

        Raises:
            RuntimeError: If this mesh already has an SDF.
        """
        if self.sdf is not None:
            raise RuntimeError("Mesh already has an SDF. Call clear_sdf() before rebuilding.")
        self.cooks.append(dict(kwargs))
        self.sdf = object()


class _Attribute:
    """A stand-in for ``ModelBuilder.CustomAttribute`` at ``SHAPE`` frequency.

    Only the fields the callback touches: ``SHAPE``-frequency attributes store overrides in a **sparse dict** keyed by
    shape index, ``None`` until something writes one — and that ``None`` is the trap the tests below exist for.
    """

    def __init__(self, default: object = 3, values: dict[int, object] | None = None) -> None:
        """Builds the attribute.

        Args:
            default: Value every shape takes when it has no override.
            values: Override dict, or ``None`` for "nothing was ever set" — which is what ``add_shape`` leaves behind.
        """
        self.name = "condim"
        self.dtype = int
        self.default = default
        self.values = values


class _Builder:
    """A stand-in for ``newton.ModelBuilder`` carrying only the parallel lists the callback reads."""

    def __init__(
        self,
        *,
        bodies: list[str],
        shape_body: list[int],
        shape_flags: list[int],
        shape_type: list[int],
        sources: list[object] | None = None,
        scales: list[tuple[float, float, float]] | None = None,
        gap: float = 0.01,
        custom_attributes: dict[str, _Attribute] | None = ...,
    ) -> None:
        """Builds a fake builder.

        Args:
            bodies: Body labels, in body order.
            shape_body: Body index per shape.
            shape_flags: Flag word per shape.
            shape_type: ``GeoType`` value per shape.
            sources: Mesh source per shape; ``None`` for a primitive.
            scales: Scale per shape.
            gap: Contact gap applied to every shape [m].
            custom_attributes: The custom-attribute registry. The default builds one with a ``mujoco:condim`` attribute
                and no overrides, which is the state ``SolverMuJoCo.register_custom_attributes`` plus ``add_shape``
                actually leaves; pass ``{}`` for a builder where the solver never registered anything.
        """
        self.body_label = list(bodies)
        self.shape_body = list(shape_body)
        self.shape_flags = list(shape_flags)
        self.shape_type = list(shape_type)
        self.shape_source = list(sources) if sources is not None else [None] * len(shape_flags)
        self.shape_scale = list(scales) if scales is not None else [(1.0, 1.0, 1.0)] * len(shape_flags)
        self.shape_count = len(shape_flags)
        self.shape_gap = [gap] * self.shape_count
        self.shape_sdf_max_resolution: list[int | None] = [None] * self.shape_count
        self.shape_sdf_narrow_band_range: list[tuple[float, float]] = [(-0.1, 0.1)] * self.shape_count
        self.shape_material_kh: list[float] = [1.0e10] * self.shape_count
        self.shape_material_ke: list[float] = [2500.0] * self.shape_count
        self.shape_material_kd: list[float] = [100.0] * self.shape_count
        self.custom_attributes = (
            {CONDIM_ATTRIBUTE: _Attribute()} if custom_attributes is ... else dict(custom_attributes or {})
        )
        self.shape_material_mu_torsional: list[float] = [0.005] * self.shape_count
        self.shape_material_mu_rolling: list[float] = [0.0001] * self.shape_count


class _Array:
    """The ``numpy()`` accessor a warp array exposes."""

    def __init__(self, values: np.ndarray) -> None:
        """Wraps an array.

        Args:
            values: The array a warp array would hand back.
        """
        self._values = values

    def numpy(self) -> np.ndarray:
        """Returns the wrapped array.

        Returns:
            The array.
        """
        return self._values


class _Namespace:
    """A finalized model's ``mujoco`` namespace, where the solver's custom attributes land."""

    def __init__(self, condim: np.ndarray | None) -> None:
        """Builds the namespace.

        Args:
            condim: Per-shape contact dimensions, or ``None`` to build a namespace with no ``condim`` at all — the
                state a model is in when the custom attribute was registered on a different builder.
        """
        if condim is not None:
            self.condim = _Array(condim)


class _Model:
    """Just the handful of attributes the two read-backs touch."""

    def __init__(self, *, flags: np.ndarray | None = None, condim: np.ndarray | None = None) -> None:
        """Builds a fake finalized model.

        Args:
            flags: Per-shape flag words.
            condim: Per-shape contact dimensions, or ``None`` for a model that does not carry the attribute.
        """
        self.shape_flags = _Array(np.zeros(4, dtype=np.int32) if flags is None else flags)
        self.shape_count = int(flags.size) if flags is not None else 4
        self.mujoco = _Namespace(condim)


def _scene() -> _Builder:
    """Returns a builder shaped like the move-cup scene's four interesting shapes.

    A palm-like ``CONVEX_MESH`` that is *not* asked for, a box object, a finger hull, and the finger's visual mesh —
    the last of which is the trap: it shares the finger's body label and must not be selected, because it does not
    collide.

    Returns:
        The fake builder.
    """
    hull = _Mesh()
    visual = _Mesh()
    return _Builder(
        bodies=["/World/envs/env_0/Robot/panda_hand", "/World/envs/env_0/Cup_yellow", "/World/envs/env_0/Robot/panda_leftfinger"],
        shape_body=[0, 1, 2, 2],
        shape_flags=[COLLIDE_SHAPES, COLLIDE_SHAPES | VISIBLE, COLLIDE_SHAPES, VISIBLE],
        shape_type=[CONVEX_MESH, BOX, CONVEX_MESH, MESH],
        sources=[_Mesh(), None, hull, visual],
        gap=0.01,
    )


@pytest.fixture()
def installed(monkeypatch):
    """Installs a fake builder on the manager for the duration of one test.

    Args:
        monkeypatch: pytest's patcher.

    Yields:
        A callable taking a builder and returning it, so a test can read the attributes after ``apply``.
    """
    holder: dict[str, _Builder] = {}

    def install(builder: _Builder) -> _Builder:
        monkeypatch.setattr(deps.NewtonManager, "_builder", builder, raising=False)
        holder["builder"] = builder
        return builder

    yield install

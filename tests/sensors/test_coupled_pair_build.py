"""The coupler manager's own seams: the contact slot, the VBD capacity, and the entry factory.

Upstream's build constructs real solvers, so these checks replace it and exercise only the subclass's work around it:
the flags it sets, the capacity it writes onto the soft entry, and the solver handles it records. The hooks themselves
are checked where they are used (a pad's carry, an audio attachment) rather than by stepping a model.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from sensetwin.sensors.tactile.backends import newton_coupler  # noqa: E402


class _VBD:
    """Stands in for ``VBDSolverCfg``, which the build sizes from the model."""

    rigid_body_particle_contact_buffer_size = 0


class _Manager:
    """The canonical slots the subclass publishes and the contact sensors read."""

    _report_contacts = False
    _supports_contact_sensors = False
    _solver = None


def _resolve(manager: _Manager):
    def resolve(name: str) -> tuple[Any, str]:
        if name == "NewtonManager":
            return manager, "fake"
        if name == "VBDSolverCfg":
            return _VBD, "fake"
        raise KeyError(name)

    return resolve


def _install_upstream_build(monkeypatch: Any, base: Any, manager: _Manager) -> None:
    """Replaces the upstream build with one that only records what the subclass then reads."""

    def build(cls: Any, model: Any, solver_cfg: Any) -> None:
        cls._entry_solvers = {"rigid": "rigid-solver"}
        manager._solver = "coupled-solver"
        manager._supports_contact_sensors = False

    manager_cls = base.__mro__[2]
    monkeypatch.setattr(manager_cls, "_build_solver", classmethod(build))


def test_the_build_bypasses_the_contact_refusal_and_keeps_the_slot(
    monkeypatch: Any,
) -> None:
    """The base refuses a run that reports contacts and pre-empts the canonical slot; neither survives here."""
    base = newton_coupler.coupler_base_class()
    manager = _Manager()
    manager._report_contacts = True
    monkeypatch.setattr(newton_coupler, "resolve_symbol", _resolve(manager))
    _install_upstream_build(monkeypatch, base, manager)

    base._build_solver(
        SimpleNamespace(particle_count=8, device="cpu"),
        SimpleNamespace(entries=[SimpleNamespace(solver_cfg=_VBD())]),
    )

    assert manager._report_contacts is True
    assert manager._supports_contact_sensors is True
    assert manager._solver == "coupled-solver"
    assert base._entry_solvers["rigid"] == "rigid-solver"


def test_the_build_sizes_the_vbd_entry_from_the_model(
    monkeypatch: Any,
) -> None:
    """A capacity is a property of the finalized model, so it is written where the model is in hand."""
    base = newton_coupler.coupler_base_class()
    manager = _Manager()
    monkeypatch.setattr(newton_coupler, "resolve_symbol", _resolve(manager))
    _install_upstream_build(monkeypatch, base, manager)
    soft = _VBD()

    base._build_solver(
        SimpleNamespace(particle_count=1024, device="cpu"),
        SimpleNamespace(entries=[SimpleNamespace(solver_cfg=soft)]),
    )

    assert soft.rigid_body_particle_contact_buffer_size == 1024


def test_the_entry_factory_records_the_solver_it_builds(
    monkeypatch: Any,
) -> None:
    """The rigid half is found by entry name, without this module importing ``SolverMuJoCo``."""
    from sensetwin.sim.upstream import resolve_symbol

    class _Factory:
        @classmethod
        def _create_solver(cls, model: Any, cfg: Any) -> str:
            return "solver"

    base = newton_coupler.coupler_base_class()
    CouplerEntryCfg = resolve_symbol("CouplerEntryCfg")[0]
    base._entry_solvers = {}
    entry = base._ResolvedEntry(
        config=CouplerEntryCfg(
            name="rigid",
            solver_cfg=SimpleNamespace(class_type=_Factory),
        ),
        bodies=[],
        particles=[],
        joints=[],
        shapes=[],
    )

    built = base._build_entry(entry)
    solver = built.solver(object())

    assert solver == "solver"
    assert base._entry_solvers["rigid"] == "solver"


def test_the_pressable_sentinel_expands_to_the_models_bodies(
    monkeypatch: Any,
) -> None:
    """The dynamic "palm, jaws and every non-robot body" rule is resolved at build time, not in a static config."""
    import warp as wp

    CouplerProxyMappingCfg = newton_coupler.resolve_symbol("CouplerProxyMappingCfg")[0]
    proxy = CouplerProxyMappingCfg(
        source="rigid",
        destination="soft",
        bodies=[newton_coupler.PRESSABLE_BODIES],
    )
    model = SimpleNamespace(
        body_label=[
            "/World/envs/env_0/Robot/panda_hand",
            "/World/envs/env_0/Robot/panda_upper_arm",
            "/World/envs/env_0/Obj",
        ],
        shape_body=wp.array(
            np.array([0, 1, 2], dtype=np.int32), dtype=wp.int32
        ),
        shape_flags=wp.array(
            np.array([2, 2, 2], dtype=np.int32), dtype=wp.int32
        ),
    )

    resolved = newton_coupler.coupler_base_class()._resolve_proxy(model, proxy)

    assert resolved.bodies == [0, 2]


def test_pressable_bodies_selects_one_entry_point_per_world() -> None:
    """Every world's palm, jaws and free objects, not just the first environment's."""
    model = SimpleNamespace(
        body_label=[
            "/World/envs/env_0/Robot/panda_hand",
            "/World/envs/env_0/Robot/panda_leftfinger",
            "/World/envs/env_0/Robot/panda_upper_arm",
            "/World/envs/env_0/Obj/cube",
            "/World/envs/env_1/Robot/panda_hand",
            "/World/envs/env_1/Obj/cube",
        ]
    )

    assert newton_coupler.pressable_bodies(model) == [0, 1, 3, 4, 5]

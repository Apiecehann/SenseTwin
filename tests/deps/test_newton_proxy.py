"""`deps/newton_proxy.py`: Newton's virtual-proxy coupler, built as a second named pad coupling.

Everything here is real except the model: the coupler's own module is imported, the manager class is built, and the
dispatch a task states a coupling through is exercised on the task's own physics block. What a scene would add — a
built model, a solved sub-step — is `tests/integration/test_tactile_pad.py`'s, and what the coupler *carries* is
`docs/04-hardware` §14.7's. What this file pins is the three things a reader cannot check by looking:

* **the names are Newton's**, and they are reached through this seam rather than imported by the framework;
* **the proxy is a selection rule and not a list** — the palm, the jaws and everything that is not a link of the robot,
  because a particle solver can only contact geometry that is inside it;
* **the coupling is a name and not a branch**, so both couplings build and an unknown one names the two it has.
"""

from __future__ import annotations

import inspect
import types

import pytest

wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")
pytest.importorskip("newton")

import deps.newton_proxy as module  # noqa: E402

from deps._upstream import resolve_symbol  # noqa: E402
from deps.newton_pad import (  # noqa: E402
    MANAGER_CLASS_NAME,
    MANAGER_CLASS_TYPE,
    PAD_COUPLING_COUPLED,
    PAD_COUPLING_PROXY,
    PAD_COUPLINGS,
    pad_solver,
)
from deps.newton_proxy import (  # noqa: E402
    ENTRY_RIGID,
    ENTRY_SOFT,
    FINGER_BODY_NAMES,
    HAND_BODY_NAME,
    PROXY_MANAGER_CLASS_NAME,
    PROXY_MANAGER_CLASS_TYPE,
    coupled_module,
    manager_class,
    proxy_bodies,
)


def test_the_coupler_is_newtons_and_its_destination_answers_what_it_calls() -> None:
    """The module, the names it is built from, and the contract that makes VBD a *destination* rather than a source.

    The last is the load-bearing one: the proxy route resolves the rigid-particle contact **inside** the particle solve
    because ``SolverVBD`` implements the two calls a coupler makes on a destination — the pre-contact hook and the wrench
    harvest — and a coupler whose destination cannot answer one of them has nowhere to put the reaction.
    """
    coupled = coupled_module()
    for name in ("SolverCoupled", "SolverCoupledProxy", "CouplingInterface", "ModelView"):
        assert hasattr(coupled, name), f"Newton's coupled module carries no {name!r}, so the coupler cannot be built"
    assert hasattr(coupled.SolverCoupled, "Entry"), "an entry is a nested record of the coupler"
    assert hasattr(coupled.SolverCoupledProxy, "Proxy") and hasattr(coupled.SolverCoupledProxy, "Config")

    SolverVBD = resolve_symbol("SolverVBD")[0]
    assert isinstance(SolverVBD, type)
    for hook in ("coupling_prepare_proxy_contacts", "coupling_harvest_proxy_wrenches"):
        assert callable(getattr(SolverVBD, hook, None)), (
            f"SolverVBD has no {hook!r}, so it cannot be the destination of a proxy: the contact would be resolved by "
            f"a solver that cannot hand its wrench back"
        )


def test_the_proxy_is_the_palm_the_jaws_and_everything_that_is_not_a_link() -> None:
    """The selection rule, on the labels a built scene carries — the prim paths, not the names a config states.

    The palm and the jaws are the pad's own attachment, and a pad that did not bring its own finger into the soft solve
    would read the contact's *other* half; every other non-link body is something a pad can press, and a body whose
    shape reaches a particle solver without its body arrives as geometry with no transform (measured: the pad that met
    one scattered to **153 mm** on its first contact step).
    """
    model = types.SimpleNamespace(
        body_label=[
            "/World/envs/env_0/Robot/panda_link0",
            "/World/envs/env_0/Robot/panda_link7",
            "/World/envs/env_0/Robot/panda_hand",
            "/World/envs/env_0/Robot/panda_leftfinger",
            "/World/envs/env_0/Robot/panda_rightfinger",
            "/World/envs/env_0/Cup_blue",
            "/World/envs/env_0/Table",
            "/World/envs/env_1/Robot/panda_hand",
            "/World/envs/env_1/Cup_blue",
        ]
    )
    assert proxy_bodies(model) == [2, 3, 4, 5, 6, 7, 8], (
        "a link is not a proxy and nothing else is excluded: the hand and the fingers are the attachment, and the cups "
        "and the table are what a pad presses"
    )
    assert proxy_bodies(types.SimpleNamespace(body_label=["/World/Robot/panda_link1"])) == [], (
        "a scene with no palm and no free body has nothing to proxy, which is what `_build_solver` refuses"
    )


def test_the_two_names_are_the_sensor_tiers_own_and_not_a_second_spelling() -> None:
    """The literal names this module states are the ones the contact sensor tier states, asserted rather than imported.

    They are spelled out here because this module is imported on the **physics** path and the sensor tier's kind registry
    is a graph a solver does not need; the pair is kept together by this assertion rather than by an import.
    """
    from hardware.sensors.contact import FINGER_BODIES, HAND_BODY_EXPR

    assert HAND_BODY_NAME == HAND_BODY_EXPR
    assert FINGER_BODY_NAMES == FINGER_BODIES


def test_the_manager_is_built_once_and_named_what_the_scene_dispatches_on() -> None:
    """A subclass of the coupled manager, cached, and named ``newton*`` because the scene refuses anything else.

    ``InteractiveScene`` dispatches on the manager's own name and refuses one that does not start with ``newton`` as an
    unsupported physics backend, so the name is a contract rather than a description.
    """
    base = resolve_symbol("NewtonCoupledMJWarpVBDManager")[0]
    first, second = manager_class(), manager_class()
    assert first is second, "a config that declares no pad must not pay for a second class"
    assert issubclass(first, base), "the proxy manager keeps everything that is not the solve"
    assert first is not base and first.__name__.lower().startswith("newton")
    assert getattr(module, PROXY_MANAGER_CLASS_NAME, None) is first, (
        "the class is published under its own name so a config can state it as a string"
    )
    assert PROXY_MANAGER_CLASS_TYPE.endswith(f":{PROXY_MANAGER_CLASS_NAME}")


def test_a_coupling_is_a_name_and_a_run_states_it_on_its_sensor_block() -> None:
    """Both couplings build from the task's own physics block, and an unknown one names the two there are.

    The dispatch is :func:`deps.newton_pad.pad_solver`, and this is the statement that makes a third coupling a registry
    entry and a section rather than a branch in a caller.
    """
    from tasks.move_cup.cfg import MoveCupCfg

    physics = MoveCupCfg().sim.physics
    coupled = pad_solver(physics, coupling=PAD_COUPLING_COUPLED)
    proxy = pad_solver(physics, coupling=PAD_COUPLING_PROXY)
    assert coupled.solver_cfg.class_type == MANAGER_CLASS_TYPE
    assert proxy.solver_cfg.class_type == PROXY_MANAGER_CLASS_TYPE
    for built in (coupled, proxy):
        assert built.solver_cfg.rigid_solver_cfg.to_dict() == physics.solver_cfg.to_dict(), (
            "the rigid half is the task's own solver block either way, so the grasp a task measured is the one it runs"
        )
        assert built.num_substeps == physics.num_substeps and built.use_cuda_graph

    with pytest.raises(ValueError) as refused:
        pad_solver(physics, coupling="admm")
    message = str(refused.value)
    assert PAD_COUPLING_COUPLED in message and PAD_COUPLING_PROXY in message, (
        "a config error names the values the field takes rather than raising a KeyError"
    )
    assert PAD_COUPLINGS == (PAD_COUPLING_PROXY, PAD_COUPLING_COUPLED)


def test_a_run_that_states_no_coupling_is_proxied() -> None:
    """The default route, asserted in the three places it is written so none of them can drift away alone.

    A padded run states no coupling and has to be proxied, and that one decision is written three times: the field's
    default, the registry's first entry and :func:`pad_solver`'s own keyword. A reader who changes one of them is told
    here, rather than by a run that quietly resolved the contact the other way.
    """
    from tasks.cfg import SensorsCfg  # noqa: PLC0415 - the tier's config, imported here so a bare `deps` import stays cheap
    from tasks.move_cup.cfg import MoveCupCfg  # noqa: PLC0415

    assert SensorsCfg().pad_coupling == PAD_COUPLING_PROXY, "a sensor block that declares no coupling is proxied"
    assert PAD_COUPLINGS[0] == SensorsCfg().pad_coupling, (
        "the registry states the default first, so listing the couplings is also stating which one a run gets"
    )
    assert pad_solver(MoveCupCfg().sim.physics).solver_cfg.class_type == PROXY_MANAGER_CLASS_TYPE, (
        "a caller that names no coupling gets the proxy, not whatever pad_solver was last written with"
    )


def test_the_entry_names_are_the_couplers_own_words() -> None:
    """Two names, because the coupler partitions one model and a name is what a proxy points at."""
    assert (ENTRY_RIGID, ENTRY_SOFT) == ("rigid", "soft")
    assert MANAGER_CLASS_NAME != PROXY_MANAGER_CLASS_NAME, (
        "the two couplings publish different managers, which is what lets one run state either"
    )


def test_the_proxy_manager_sizes_the_particle_contact_list_from_the_model() -> None:
    """The capacity ``SolverVBD`` needs is a property of the **model**, so it is stated where the model is in hand.

    Newton allocates one particle-contact list per rigid body and drops what does not fit, reporting it from *inside* the
    kernel — where no Python-level counter can see it — so an undersized list is a contact the solve did not apply rather
    than an error. A gel is what makes the list too small: measured on a lattice body,
    ``Per-body particle contact buffer overflowed 262 > 256`` fired **47,420** times across
    `tests/integration/test_tactile_pad.py`'s tactile cases, and the press the pads read over that close is then not the
    contact the solve applied. The coupled manager has sized the list since this framework shipped a lattice
    (:func:`deps.newton_pad.particle_contact_buffer`), and this is the statement that the *other* route does too.

    Asserted on the **source**, which is weaker than a measurement and is the strongest statement available here: the
    capacity can only be computed from a *finalized* model, and this file builds none. The scene that does is where the
    capacity is measured rather than scanned — `tests/integration/test_tactile_pad.py` builds the play variant on this
    route and asserts the press its pads read, which an undersized list would move. A scan is the half that stays true of
    this file's own scope.
    """
    source = inspect.getsource(module)
    assert "particle_contact_buffer" in source, (
        "the proxy manager does not size VBD's per-body particle-contact list, so a lattice's contact is dropped "
        "silently and the press the pads read is not the one the solve applied"
    )
    assert "rigid_body_particle_contact_buffer_size" in source, (
        "the capacity `particle_contact_buffer` computes has to reach `SolverVBD`'s own parameter, by that name"
    )
    assert source.index("rigid_body_particle_contact_buffer_size") > source.index("def manager_class"), (
        "the capacity belongs in the manager's own builder, which is the one place a finalized model is in hand"
    )

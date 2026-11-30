"""Verifier: does the friction the framework configures actually reach the Newton solver?

A physics parameter is only real once the *solver's own model* holds it. This stack has already burned three rounds on
parameters that were written to a USD attribute Newton never reads — ``RigidBodyPropertiesCfg(disable_gravity=True)``,
which the Newton path drops silently, is the documented one (``docs/04-hardware``). Friction is the same shape of
risk, one layer deeper: Newton's ``ModelBuilder.ShapeConfig.mu`` defaults to **1.0**, so *any* experiment that sets
friction to 1.0 is measuring the default against itself.

So this tool does not ask "did the spawner accept the argument" — it reads ``Model.shape_material_mu`` off the built
Newton model, next to the shape labels, and reports the friction the solver will actually use per shape.

Usage::

    python tools/diag_friction.py                    # the task's own configuration
    python tools/diag_friction.py --friction 3.0     # override the sim material's friction

Exit code is ``0`` when the *objects* the grasp depends on (the cups and the table) carry the friction the configuration
asked for, and ``1`` otherwise: a mismatch means the number is in the USD but not in the physics.

Only the objects are required to carry it. Newton resolves a contact's friction as the **maximum** of the two shapes'
values (``newton/_src/solvers/mujoco/kernels.py``, equal-priority branch), so a cup at 3.0 makes every cup-cup,
cup-table and cup-jaw contact resolve to 3.0 while the robot's own shapes legitimately stay at Newton's default of 1.0.

**Sliding friction is only one of the three terms, and the other two are inert below a contact dimension of 4 and 6.**
A MuJoCo contact's ``friction`` is a triple — sliding, torsional (resistance to spinning *at* the contact point) and
rolling — and the solver only uses the second and third when the contact's ``condim`` is at least 4 and 6 respectively.
``condim`` is the ``mjc:condim`` custom attribute (``solvers/mujoco/solver_mujoco.py``, default **3**), which nothing
in a *configuration* can reach: it lives on the model builder, so the framework sets it from a ``MODEL_INIT`` callback
(``deps.newton_contact``). The ``condim`` column is therefore the one that decides whether the two rotational
coefficients in the same row mean anything, and it is read **twice** — off the Newton model the solver was handed, and
off the MuJoCo geoms the solver built — because those two readings can disagree and only the second is physics.

**Two readings, and the earlier single one was unsound.** This tool used to fall back to MuJoCo's default of 3 whenever
``model.mujoco.condim`` was missing, which reports the same "condim = 3 on every shape" for a model that *defaulted*
to 3 and for one where the attribute was not present at all — so it could not have detected the framework's own write
failing. It now raises on a missing attribute, and prints the solver's per-shape resolution beside the model's.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deps import NewtonManager  # noqa: E402
from deps.newton_contact import contact_dimensions, solver_contact_dimensions  # noqa: E402
from tasks.move_cup.assets import CONTACT_FRICTION  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

GROUPS: tuple[tuple[str, str], ...] = (
    ("cup", "Cup_"),
    ("table", "Table"),
    ("jaw", "finger"),
    ("arm", "panda_"),
)
"""Shape-label substring to report, in order. The first matching group wins."""

CARRYING_GROUPS: tuple[str, ...] = ("cup", "table")
"""Groups that must carry the configured friction. The rest are reported, not required — see the module docstring."""

DIMENSION_GROUPS: tuple[str, ...] = ("cup",)
"""Groups that must carry the configured contact dimension [-].

The objects alone, and the **maximum** rule is why: Newton resolves a pair's dimension as the larger of the two shapes'
(``newton/_src/solvers/mujoco/kernels.py``, ``contact_params``), so the table and the jaws inherit it from the object
they touch. Requiring it of the table as well would demand a write the framework deliberately does not make.
"""


def _optional(model: object, name: str, count: int) -> np.ndarray:
    """Returns one of the model's per-shape arrays, or zeros when this Newton build does not carry it.

    Args:
        model: The built Newton model.
        name: Attribute name on the model.
        count: Number of shapes, for the length of the fallback.

    Returns:
        ``(count,)`` float values.
    """
    value = getattr(model, name, None)
    if value is None:
        return np.zeros(count)
    return np.asarray(value.numpy(), dtype=np.float64)


def build(friction: float | None, condim: int | None = None) -> MoveCupEnv:
    """Builds the one-environment play scene, optionally with an overridden friction or contact dimension.

    Args:
        friction: Value to write to the cups' and table's bound material. ``None`` leaves the task's own asset
            constant alone. Note that this deliberately patches the *shape* materials rather than
            ``SimulationCfg.physics_material``: the latter is the field the reference task uses and the Newton path
            ignores, so overriding it here would report a mismatch that says nothing about the scene.
        condim: Contact dimension to ask the objects' colliders for. ``None`` leaves the task's own value; ``3`` is
            MuJoCo's default and the pre-change scene, which is what the baseline reading wants.

    Returns:
        The environment, already built, so the physics model exists.
    """
    from tasks.move_cup.assets import CUP_ASSET_NAMES, contact_material

    cfg = MoveCupPlayCfg()
    cfg.scene.num_envs = 1
    # The CUDA graph is deliberately *not* overridden.
    if friction is not None:
        material = contact_material(friction)
        for name in CUP_ASSET_NAMES:
            getattr(cfg.scene, name).spawn.physics_material = material
        cfg.scene.table.spawn.physics_material = material
    if condim is not None:
        cfg.contact_condim = int(condim)
    return MoveCupEnv(cfg)


def _span(values: list[int]) -> str:
    """Formats a group's distinct integer values as one short cell.

    Args:
        values: Ascending distinct values.

    Returns:
        The single value when there is one, or ``"a,b"`` when a group genuinely spans several — which is normal for
        the geoms column, because the arm's geoms keep MuJoCo's default while the objects' do not.
    """
    if not values:
        return "-"
    if len(values) == 1:
        return str(values[0])
    return ",".join(str(value) for value in values)


def report(env: MoveCupEnv, friction: float | None, condim: int | None) -> int:
    """Prints the friction and the contact dimension held by the solver, per shape group.

    Args:
        env: The built environment.
        friction: The value the configuration asked for, or ``None`` to take the task's own asset constant.
        condim: The dimension the caller asked for, or ``None`` to take the task's own value.

    Returns:
        The number of *object* shapes whose friction or contact dimension disagrees with what was configured.
    """
    asked = CONTACT_FRICTION if friction is None else float(friction)
    asked_dim = int(env.cfg.contact_condim) if condim is None else int(condim)
    default = float(env.cfg.sim.physics_material.dynamic_friction)
    print(f"configured objects: mu = {asked}, condim = {asked_dim}; SimulationCfg.physics_material = {default} "
          f"(ignored by the Newton path)")
    print(f"expecting the solver to hold mu = {asked} on every cup and the table, and condim = {asked_dim} on every cup")
    print(f"(Newton's own defaults are mu = 1.0 and condim = 3; the pads take the dimension from the object they touch)\n")

    model = NewtonManager.get_model()
    labels = list(model.shape_label) if model.shape_label is not None else []
    mu = np.asarray(model.shape_material_mu.numpy(), dtype=np.float64)
    mu_torsional = _optional(model, "shape_material_mu_torsional", len(labels))
    mu_rolling = _optional(model, "shape_material_mu_rolling", len(labels))
    condim = contact_dimensions()
    resolved = solver_contact_dimensions()

    values_by_group: dict[str, list[float]] = {}
    torsional_by_group: dict[str, list[float]] = {}
    rolling_by_group: dict[str, list[float]] = {}
    condim_by_group: dict[str, list[int]] = {}
    resolved_by_group: dict[str, list[int]] = {}
    example_by_group: dict[str, str] = {}
    mismatched = 0
    for index, (label, value) in enumerate(zip(labels, mu, strict=True)):
        group = next((name for name, token in GROUPS if token in label), "other")
        values_by_group.setdefault(group, []).append(float(value))
        torsional_by_group.setdefault(group, []).append(float(mu_torsional[index]))
        rolling_by_group.setdefault(group, []).append(float(mu_rolling[index]))
        condim_by_group.setdefault(group, []).append(int(condim[index]))
        if int(resolved[index]) >= 0:
            # Only the shapes the solver actually turned into a geom: a visual mesh is not a contact, and reporting
            # its ``-1`` as a dimension would put a dash in a column that is meant to be a reading.
            resolved_by_group.setdefault(group, []).append(int(resolved[index]))
        example_by_group.setdefault(group, label)
        if group in CARRYING_GROUPS and abs(float(value) - asked) > 1e-6:
            mismatched += 1
        if group in DIMENSION_GROUPS and int(condim[index]) != asked_dim:
            mismatched += 1

    print(
        f"{'group':<8}{'shapes':>7}{'mu':>9}{'mu_tors':>10}{'mu_roll':>10}{'condim':>8}{'as geoms':>10}  "
        f"{'must carry':<11} example"
    )
    for group in (*[name for name, _ in GROUPS], "other"):
        values = values_by_group.get(group)
        if not values:
            continue
        required = "yes" if group in CARRYING_GROUPS else "no"
        dims = sorted(set(condim_by_group[group]))
        geoms = sorted(set(resolved_by_group.get(group, [])))
        print(
            f"{group:<8}{len(values):>7}{min(values):>9.4f}"
            f"{min(torsional_by_group[group]):>10.4f}{min(rolling_by_group[group]):>10.4f}"
            f"{_span(dims):>8}{_span(geoms) if geoms else '-':>10}  "
            f"{required:<11} {example_by_group.get(group, '')}"
        )

    print(f"\n{'group':<8}{'condim seen as geoms':>22}   torsional and rolling friction")
    for group in (*[name for name, _ in GROUPS], "other"):
        dims = sorted(set(resolved_by_group.get(group, [])))
        if not dims:
            continue
        highest = max(dims)
        live = "applied" if highest >= 6 else ("torsional only" if highest >= 4 else "NOT applied")
        print(f"{group:<8}{_span(dims):>22}   {live} (MuJoCo reads friction[1] at condim >= 4, friction[2] at >= 6)")

    if mismatched:
        print(
            f"\nMISMATCH: {mismatched} object shape(s) do not carry mu = {asked} or condim = {asked_dim}. "
            "The material or the dimension is not reaching the solver."
        )
        return mismatched
    print(
        f"\nOK: every cup and the table carry mu = {asked}, and every cup carries condim = {asked_dim}. Contact takes "
        f"the maximum of the two shapes' values, so a cup-pad or cup-table pair resolves to mu = {asked} and the "
        f"pad's own dimension is irrelevant."
    )
    return 0


def main() -> int:
    """Runs the verifier.

    Returns:
        ``0`` when the configured friction reached every contact shape and the configured contact dimension reached
        every object.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--friction", type=float, default=None)
    parser.add_argument(
        "--condim",
        type=int,
        default=None,
        help="contact dimension to ask the objects for; 3 reproduces the pre-change scene",
    )
    args = parser.parse_args()

    env = build(args.friction, args.condim)
    return report(env, args.friction, args.condim)


if __name__ == "__main__":
    raise SystemExit(main())

"""Module 04's planner: the cuRobo seam, and the round trip that proves it runs.

Two layers, deliberately separated by cost. The fast tests pin the *structure* — that cuRobo stays behind ``deps``,
and that the symbol table actually names the public cuRobo modules rather than the private ones that were renamed
wholesale in 0.8. The ``slow`` tests build a real solver on the GPU and check the only property that matters: that a
pose can be forward-kinematicked, recovered by inverse kinematics from a *different* seed, and forward-kinematicked
back onto the target.

That round trip is worth a GPU test because cuRobo is importable without being runnable: every FK/IK call needs a CUDA
kernel backend (``cuda.core`` here), and without one the import succeeds and the first solve raises. Only a solve
distinguishes the two states.

One caution for anyone extending this file: it is the only module in the suite that allocates GPU memory *and* runs
before the Newton integration test in the same process. On the first full-suite run after the cuRobo CUDA backend was
installed, that integration test failed once (assertion not captured, not reproduced in the following three full runs).
The planner fixture therefore frees its solver on teardown, so a new GPU test here cannot make the integration test's
outcome depend on test ordering.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

import deps
from hardware.planning import (
    CUROBO_ROBOT,
    CUROBO_TOOL_FRAME,
    CuRoboPlanner,
    IkSolution,
    LinkPose,
)

#: Every cuRobo symbol the planner resolves through the seam, and the public module it must come from. Pinning the
#: module — not just the name — is the point: 0.8 moved everything into ``curobo._src``, and the reference project's
#: planner broke precisely because it imported the old paths.
CUROBO_SEAM = {
    "InverseKinematics": "curobo.inverse_kinematics",
    "InverseKinematicsCfg": "curobo.inverse_kinematics",
    "Kinematics": "curobo.kinematics",
    "KinematicsCfg": "curobo.kinematics",
    "JointState": "curobo.types",
    "Pose": "curobo.types",
    "GoalToolPose": "curobo.types",
    "get_robot_path": "curobo.content",
}

PLANNER_SOURCE = Path(__file__).resolve().parents[2] / "hardware" / "planning" / "curobo_planner.py"


def _imported_roots(tree: ast.Module, *, top_level_only: bool = False) -> set[str]:
    """Top-level package names imported by a module, at any depth or only at module level."""
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    roots: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


# --------------------------------------------------------------------------- the seam


def test_the_seam_declares_every_curobo_symbol_the_planner_needs():
    """A missing symbol would not fail until a planner was constructed, which needs a GPU."""
    missing = sorted(set(CUROBO_SEAM) - set(deps.available_symbols()))
    assert not missing, f"deps cannot resolve {missing}"


def test_the_seam_resolves_them_to_curobos_public_modules():
    """Public modules only.

    ``curobo._src`` holds the implementation, but depending on it would pin this project to private names the vendor
    has already renamed once. The curated modules under ``curobo/`` are the vendor's own stability promise, so the
    seam asserts against those exact paths.
    """
    resolved = deps.resolve_upstream(*CUROBO_SEAM)
    for name, expected_module in CUROBO_SEAM.items():
        assert resolved[name] == f"{expected_module}.{name}", (
            f"{name} resolved to {resolved[name]}, not {expected_module}.{name}"
        )


def test_the_planner_imports_curobo_only_through_the_seam():
    """The dependency-direction rule, enforced on the new module rather than merely documented.

    cuRobo is a second third-party stack, and a second stack reachable from anywhere would make the seam decorative.
    """
    roots = _imported_roots(ast.parse(PLANNER_SOURCE.read_text(encoding="utf-8")))
    assert "curobo" not in roots, f"cuRobo is imported directly in {PLANNER_SOURCE.name}; it must go through deps"
    assert "deps" in roots, "the planner is expected to reach cuRobo through the deps seam"


def test_the_planner_does_not_import_a_cuda_stack_at_module_level():
    """``import hardware`` must stay cheap and must not pull a CUDA stack.

    This is why the cuRobo imports live inside methods: the seam resolves lazily, so a caller that never constructs a
    planner never pays for one.
    """
    tree = ast.parse(PLANNER_SOURCE.read_text(encoding="utf-8"))
    assert "curobo" not in _imported_roots(tree, top_level_only=True)


def test_the_robot_and_tool_frame_are_named_explicitly():
    """The tool frame is *not* the point the scripted controller controls, so it must stay a visible constant."""
    assert CUROBO_ROBOT == "franka"
    assert CUROBO_TOOL_FRAME == "panda_hand", (
        "cuRobo models the hand base; the grasp happens between the fingers, and that offset is real"
    )


# --------------------------------------------------------------------------- pure types


def test_link_pose_keeps_the_wxyz_ordering_and_reports_plain_lists():
    pose = LinkPose(
        position=torch.tensor([0.1, 0.2, 0.3]),
        quaternion=torch.tensor([1.0, 0.0, 0.0, 0.0]),
    )
    position, quaternion = pose.as_list()
    assert position == pytest.approx([0.1, 0.2, 0.3])
    # w first. Isaac Lab's USD-facing APIs use xyzw, so a silent swap here would aim the arm elsewhere.
    assert quaternion == pytest.approx([1.0, 0.0, 0.0, 0.0])


def test_ik_solution_carries_no_configuration_when_it_fails():
    """A failed solve must not hand back a plausible-looking configuration."""
    failed = IkSolution(
        success=False, q=None, position_error=0.5383, rotation_error=1.2, solve_time=0.006
    )
    assert failed.q is None and not failed.success


# --------------------------------------------------------------------------- the real thing


@pytest.fixture(scope="module")
def planner() -> CuRoboPlanner:
    """One solver for the module: building it parses a URDF and compiles CUDA kernels.

    Released explicitly on teardown. The solver holds GPU memory for its own lifetime, and this module runs *before*
    the integration test that builds a Newton scene in the same process — so leaving a few hundred MB resident would
    make that test's outcome depend on which tests ran before it.
    """
    try:
        built = CuRoboPlanner()
    except RuntimeError as exc:  # pragma: no cover - environment, not logic
        if "curobo kernel backend" in str(exc):
            pytest.skip(f"no cuRobo kernel backend installed: {exc}")
        raise
    try:
        yield built
    finally:
        del built
        torch.cuda.empty_cache()


@pytest.mark.slow
def test_the_planner_models_the_arm_and_not_the_fingers(planner: CuRoboPlanner):
    """7 actuated joints, one tool frame. The fingers are locked in the config, not modelled as DoFs."""
    assert planner.dof == 7
    assert planner.joint_names[0] == "panda_joint1"
    assert planner.joint_names[-1] == "panda_joint7"
    assert not [n for n in planner.joint_names if "finger" in n]
    assert planner.tool_frame in planner.tool_frames


@pytest.mark.slow
def test_the_planner_reports_joint_limits_from_the_urdf(planner: CuRoboPlanner):
    lower, upper = planner.joint_limits
    assert lower.shape == upper.shape == (planner.dof,)
    assert bool((upper > lower).all()), "every joint must have a non-empty range"


@pytest.mark.slow
def test_ik_recovers_a_pose_it_was_not_seeded_with(planner: CuRoboPlanner):
    """The round trip, which is the whole reason this module exists.

    The target comes from a configuration the solver is never told; the seed is the *default* configuration. A round
    trip seeded with the answer would prove nothing, and the final FK is checked here rather than trusting the error
    fields the solver reports about itself.
    """
    seed_q = planner.default_joint_position
    target_q = seed_q.clone()
    delta = torch.tensor([0.25, -0.20, 0.15, -0.30, 0.20, -0.15, 0.10], device=seed_q.device)
    target_q[: delta.numel()] += delta
    lower, upper = planner.joint_limits
    target_q = torch.clamp(target_q, lower, upper)
    assert float((target_q - seed_q).abs().max()) > 1.0e-2, "the target must not be the seed"

    target_pose = planner.forward_kinematics(target_q)
    assert bool(torch.isfinite(target_pose.position).all())

    solution = planner.solve_pose(target_pose.position, target_pose.quaternion, seed=seed_q)

    assert solution.success, f"IK failed on a reachable pose (error {solution.position_error:.4f} m)"
    assert solution.q is not None
    assert solution.q.shape == (planner.dof,)

    recovered = planner.forward_kinematics(solution.q)
    # ~1e-7 m in practice; the bound is loose so a wrong frame or a swapped quaternion order fails it.
    assert float((recovered.position - target_pose.position).norm()) < 1.0e-2


@pytest.mark.slow
def test_an_unreachable_pose_is_reported_rather_than_raised(planner: CuRoboPlanner):
    """The question the damped-least-squares servo structurally cannot answer."""
    solution = planner.solve_pose((0.90, 0.90, 0.90), (1.0, 0.0, 0.0, 0.0))
    assert not solution.success
    assert solution.q is None
    assert solution.position_error > 0.1, "the reported error should expose how far short it fell"
    assert planner.is_reachable((0.90, 0.90, 0.90), (1.0, 0.0, 0.0, 0.0)) is False


@pytest.mark.slow
def test_a_missing_orientation_is_rejected(planner: CuRoboPlanner):
    """cuRobo solves full poses; defaulting to identity would aim the wrist somewhere unasked for."""
    with pytest.raises(ValueError, match="orientation"):
        planner.solve_pose((0.4, 0.0, 0.4))  # type: ignore[call-arg]


@pytest.mark.slow
def test_a_wrong_length_configuration_is_rejected(planner: CuRoboPlanner):
    """A 9-element vector is what the *simulation* state looks like (arm plus two fingers), so this is an easy slip."""
    with pytest.raises(ValueError, match="expected 7 joints"):
        planner.forward_kinematics([0.0] * 9)

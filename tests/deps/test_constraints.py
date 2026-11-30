"""Reproduction constraints reach the right interpreter and detect version drift."""
from pathlib import Path

import pytest

from deps.constraints import constrain_plan, read_constraints, version_mismatches
from deps.installer_steps import InstallPlan, InstallStep


def test_simulation_and_converter_constraints_are_separate(tmp_path):
    sim, converter = tmp_path / "sim.txt", tmp_path / "converter.txt"
    sim.write_text("typing-extensions==4.12.2\n")
    converter.write_text("typing-extensions==4.16.0\n")
    plan = InstallPlan(steps=(
        InstallStep(arguments=("torch",), dists=("torch",)),
        InstallStep(arguments=("usd-exchange",), dists=("usd-exchange",), environment="model-converters"),
        InstallStep(arguments=(), dists=(), operation="venv"),
    ))
    bounded = constrain_plan(plan, str(sim), str(converter))
    assert bounded.steps[0].constraints == str(sim)
    assert bounded.steps[1].constraints == str(converter)
    assert bounded.steps[2].constraints == ""
    command = bounded.steps[0].command(executable="/venv/bin/python", uv="uv")
    assert command[command.index("--constraint") + 1] == str(sim)
    assert plan.steps[0].constraints == ""


def test_constraints_check_names_and_drift_without_installing_optional_packages():
    assert version_mismatches({"typing-extensions": "4.12.2"}, {"typing_extensions": "4.12.2"}) == []
    assert version_mismatches({"ovrtx": "1"}, {}) == []
    assert version_mismatches({"torch": "2.12.0+cu128"}, {"torch": "2.12.0"}) != []


@pytest.mark.parametrize("text", ["", "torch>=2\n", "torch==2.*\n", "-e /home/project\n", "torch==2\ntorch==3\n"])
def test_constraint_sheet_refuses_unpinned_or_executable_content(tmp_path, text):
    path = tmp_path / "bad.txt"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_constraints(path)


def test_cuda_binding_does_not_replace_pypi_for_transitive_dependencies():
    step = InstallStep(
        arguments=("torch>=2.10",), dists=("torch",),
        index="https://download.pytorch.org/whl/cu128",
        torch_backend="cu128", constraints="versions.txt",
    )
    command = step.command(executable="python", uv="uv")
    assert command[command.index("--torch-backend") + 1] == "cu128"
    assert "--index-url" not in command
    assert "--index-strategy" not in command
    assert command[command.index("--constraint") + 1] == "versions.txt"

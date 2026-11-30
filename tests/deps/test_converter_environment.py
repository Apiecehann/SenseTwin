"""The USD binary boundary, migration plan and worker error contract."""
from dataclasses import replace
from pathlib import Path
import subprocess

import pytest

from deps import converter_env
from deps.installer import plan_install
from deps.pins import pin_for
from tests.deps._installer_scene import facts, _absent


def test_migration_removes_shared_owners_before_reinstalling_usd(facts):
    records = dict(facts.distributions)
    records["usd-core"] = replace(records["usd-core"], importable=False, import_error="shared pxr")
    migrated = replace(facts, distributions=records, usd_exchange_in_runtime=True)
    plan = plan_install(migrated, paths=(), uv="uv")
    uninstall = next(i for i, step in enumerate(plan.steps) if step.operation == "uninstall")
    repair = next(i for i, step in enumerate(plan.steps) if "usd-core" in step.reinstall)
    assert uninstall < repair
    assert set(plan.steps[uninstall].arguments) == {
        "urdf-usd-converter", "mujoco-usd-converter", "usd-exchange",
    }
    assert plan.steps[repair].environment == ""


def test_missing_converters_are_created_and_installed_outside_simulation(facts, monkeypatch, tmp_path):
    monkeypatch.setattr(converter_env, "environment_python", lambda executable=None: tmp_path / "absent/python")
    plan = plan_install(_absent(facts, "urdf-usd-converter"), paths=(), uv="uv")
    creation = next(step for step in plan.steps if step.operation == "venv")
    install = next(step for step in plan.steps if "urdf-usd-converter" in step.dists)
    assert install.environment == "model-converters"
    assert plan.steps.index(creation) < plan.steps.index(install)
    assert pin_for("usd-exchange").floor_name in install.arguments
    command = install.command(executable="/simulation/bin/python", uv="uv")
    assert command[command.index("--python") + 1] == str(tmp_path / "absent/python")


def test_native_worker_abort_becomes_an_actionable_error(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.touch()
    monkeypatch.setattr(converter_env, "environment_python", lambda executable=None: python)
    monkeypatch.setattr(converter_env.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(
        a[0], -6, "", "USD native ABI abort",
    ))
    with pytest.raises(RuntimeError, match="-6.*USD native ABI abort"):
        converter_env.request_worker({"operation": "probe", "pins": [], "deep": True})


def test_failed_worker_is_not_reported_as_an_installed_converter(tmp_path, monkeypatch):
    monkeypatch.setattr(converter_env, "environment_python", lambda executable=None: tmp_path / "missing")
    pin = pin_for("urdf-usd-converter")
    result = converter_env.probe_environment((pin,), deep=True)[pin.dist]
    assert not result["installed"] and not result["importable"]
    assert "converter environment is missing" in result["import_error"]


def test_main_usd_runtime_matches_its_distribution_and_has_one_provider():
    import importlib.metadata as metadata
    from pxr import Usd
    from packaging.version import Version

    assert Version(".".join(map(str, Usd.GetVersion()[1:]))) == Version(metadata.version("usd-core"))
    with pytest.raises(metadata.PackageNotFoundError):
        metadata.version("usd-exchange")


def test_converter_runtime_really_resolves_native_modules_without_importing_them_here():
    import sys
    before = set(sys.modules)
    pins = tuple(pin_for(name) for name in ("urdf-usd-converter", "mujoco-usd-converter", "usd-exchange"))
    found = converter_env.probe_environment(pins, deep=True)
    assert all(entry["installed"] and entry["importable"] for entry in found.values()), found
    assert not any(name.startswith(("usdex", "urdf_usd_converter", "mujoco_usd_converter"))
                   for name in set(sys.modules) - before)


def test_partial_converter_repair_always_restores_simulation_usd(facts):
    records = dict(facts.distributions)
    records["usd-core"] = replace(records["usd-core"], importable=False, import_error="shared pxr")
    broken = replace(facts, distributions=records, usd_exchange_in_runtime=True)
    plan = plan_install(broken, paths=(), dists=("urdf-usd-converter",), uv="uv")
    assert plan.steps[0].operation == "uninstall"
    assert any("usd-core" in step.reinstall for step in plan.steps)


def test_known_native_collision_is_reported_without_importing_either_provider(monkeypatch):
    from deps import facts as facts_module
    original = facts_module.metadata.version

    def version(name):
        return "2.3.0" if name == "usd-exchange" else original(name)

    def forbidden(name):
        pytest.fail(f"conflicting USD must not reach native import: {name}")

    monkeypatch.setattr(facts_module.metadata, "version", version)
    monkeypatch.setattr(facts_module, "declared_pins", lambda: (pin_for("usd-core"),))
    monkeypatch.setattr(facts_module, "_driver_cuda", lambda: "")
    monkeypatch.setattr(facts_module, "_import_stack", forbidden)
    observed = facts_module.probe(deep=True)
    assert observed.usd_exchange_in_runtime
    assert not observed.deep
    assert not observed.distributions["usd-core"].importable
    assert any("native probes deferred" in note for note in observed.notes)


def test_worker_does_not_inherit_simulation_usd_plugins(tmp_path, monkeypatch):
    import json
    python = tmp_path / "python"
    python.touch()
    monkeypatch.setattr(converter_env, "environment_python", lambda executable=None: python)
    monkeypatch.setenv("PXR_PLUGINPATH_NAME", "/simulation/ovrtx/USD25.11")
    seen = {}

    def run(command, **kwargs):
        seen.update(kwargs["env"])
        return subprocess.CompletedProcess(command, 0,
            converter_env.RESULT_PREFIX + json.dumps({"ok": True, "result": {}}), "")

    monkeypatch.setattr(converter_env.subprocess, "run", run)
    converter_env.request_worker({"operation": "probe", "pins": [], "deep": True})
    assert "PXR_PLUGINPATH_NAME" not in seen


def test_simulation_install_excludes_exchange_but_worker_does_not(facts):
    plan = plan_install(_absent(_absent(facts, "usd-core"), "urdf-usd-converter"), paths=(), uv="uv")
    main = next(step for step in plan.steps if "usd-core" in step.dists)
    worker = next(step for step in plan.steps if "urdf-usd-converter" in step.dists)
    assert "--excludes" in main.command(uv="uv")
    assert Path(main.excludes).read_text().splitlines()[-1] == "usd-exchange"
    assert not worker.excludes and "--excludes" not in worker.command(uv="uv")


def test_consistency_check_reports_missing_transitive_dependencies(monkeypatch):
    from deps import checks
    real_requires = checks.metadata.requires

    def requires(name):
        result = list(real_requires(name) or [])
        if name == "packaging":
            result.append("osl-nonexistent-transitive-package>=1")
        return result

    monkeypatch.setattr(checks.metadata, "requires", requires)
    found = checks._closure_violations()
    assert any("osl-nonexistent-transitive-package>=1, but it is not installed" in line for line in found)


def test_simulation_usd_schema_is_an_explicit_root_with_its_importer_floor(facts):
    from importlib import metadata
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from deps.pins import roots

    pin = pin_for("newton-usd-schemas")
    assert pin in roots() and not pin.environment and not pin.carried
    assert pin.imports == ("newton_usd_schemas",)
    required = [Requirement(line) for line in metadata.requires("newton") or ()]
    declared = next(req for req in required if canonicalize_name(req.name) == pin.dist)
    assert declared.marker.evaluate({"extra": "importers"})
    assert str(declared.specifier) == pin.specifier
    absent = _absent(facts, pin.dist)
    plan = plan_install(absent, paths=(), uv="uv")
    assert plan.dists == (pin.dist,)
    assert plan.steps[0].arguments == ("newton-usd-schemas>=0.5.0",)
    assert not plan.steps[0].environment

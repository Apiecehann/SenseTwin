"""Repository checks must not consume dependencies or scratch copies as project sources."""

from pathlib import Path

from _repository_files import repository_files


def test_scans_include_owned_sources_and_exclude_environment_and_output(tmp_path: Path) -> None:
    root = tmp_path / "temp" / "project"
    owned = {"README.md", "docs/design.md", "tasks/new_untracked.py", "tests/check.py"}
    external = {
        ".venv/lib/vendor.py", "temp/clean-install/tasks/copied.py",
        "tasks/__pycache__/generated.py", "thrid-party/library/source.py",
        "third-party/library/readme.md", "runs/episode/config.py",
        ".git/hooks/script.py", ".pytest_cache/README.md",
    }
    for name in owned | external | {"assets/model.usd"}:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("unused", encoding="utf-8")
    assert {path.relative_to(root).as_posix() for path in repository_files(root)} == owned
    assert {path.relative_to(root).as_posix() for path in repository_files(root, (".py",))} == {
        "tasks/new_untracked.py", "tests/check.py"
    }

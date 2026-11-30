"""Live installer output, retries, and process cleanup without installing packages."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from deps import installer_process
from deps.installer_process import run_streaming
from deps.installer_run import run_plan
from deps.installer_steps import InstallPlan, InstallStep


def _python_step(monkeypatch: pytest.MonkeyPatch, program: str, *args: str) -> InstallPlan:
    """Use a real Python child in place of uv, with the normal plan runner."""
    command = (sys.executable, "-u", "-c", program, *args)
    monkeypatch.setattr(InstallStep, "command", lambda self, **kwargs: command)
    return InstallPlan(steps=(InstallStep(arguments=("demo",), dists=("demo",)),), upgrade=False, checked=1)


def _observe_processes(monkeypatch: pytest.MonkeyPatch) -> list[subprocess.Popen]:
    """Keep real process handles so cleanup is checked without probing PID reuse."""
    processes: list[subprocess.Popen] = []
    original = subprocess.Popen

    def start(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(installer_process.subprocess, "Popen", start)
    return processes


def test_output_arrives_before_exit_without_waiting_for_a_newline(tmp_path: Path) -> None:
    """The child can finish only after the consumer has seen both live streams."""
    ack = tmp_path / "ack"
    program = (
        "import os,sys,time; from pathlib import Path\n"
        "data='下载 10%\\r'.encode('utf-8')\n"
        "os.write(1,data[:1]); time.sleep(0.02); os.write(1,data[1:])\n"
        "os.write(2,b'network note\\r')\n"
        "end=time.monotonic()+5\n"
        "while not Path(sys.argv[1]).exists() and time.monotonic()<end: time.sleep(0.01)\n"
        "if not Path(sys.argv[1]).exists(): sys.exit(9)\n"
        "print('finished',flush=True)\n"
    )
    seen = {"stdout": "", "stderr": ""}

    def receive(stream: str, text: str) -> None:
        seen[stream] += text
        if "下载 10%\r" in seen["stdout"] and "network note\r" in seen["stderr"]:
            ack.touch()

    result = run_streaming(
        [sys.executable, "-u", "-c", program, str(ack)], timeout=7, on_output=receive,
    )
    assert result.returncode == 0
    assert ack.exists()
    assert result.stdout == "下载 10%\rfinished\n"
    assert result.stderr == "network note\r"


def test_a_quiet_process_does_not_add_fake_progress_or_scroll_notices() -> None:
    """Only the installer knows its download progress."""
    messages: list[str] = []
    result = run_streaming(
        [sys.executable, "-u", "-c", "import time; time.sleep(0.2)"],
        timeout=5, on_output=lambda stream, text: messages.append(text),
    )
    assert result.returncode == 0
    assert messages == []
    assert result.stdout == result.stderr == "", "status notices are not child output"


def test_failures_are_shown_before_retry_and_success_keeps_its_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The original error is visible during the retry delay, not only at the end."""
    counter = tmp_path / "attempt"
    program = (
        "import sys; from pathlib import Path\n"
        "p=Path(sys.argv[1]); attempt=int(p.read_text())+1 if p.exists() else 1\n"
        "p.write_text(str(attempt))\n"
        "print('network failure' if attempt==1 else 'installed',file=sys.stderr,flush=True)\n"
        "sys.exit(1 if attempt==1 else 0)\n"
    )
    plan = _python_step(monkeypatch, program, str(counter))
    output: list[str] = []
    waits: list[float] = []

    def pause(seconds: float) -> None:
        assert "network failure" in "".join(output)
        assert "Retrying" in "".join(output)
        waits.append(seconds)

    outcome = run_plan(
        plan, attempts=2, sleeper=pause,
        on_output=lambda stream, text: output.append(text),
    )
    assert outcome.ok and outcome.steps[0].attempts == 2
    assert len(waits) == 1 and "installed" in outcome.steps[0].stderr
    assert "attempt 1/2" in "".join(output) and "attempt 2/2" in "".join(output)


def test_final_failure_keeps_bounded_tails_and_stops_later_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming drains both pipes, while the stored result stays small."""
    plan = _python_step(
        monkeypatch,
        "import os,sys; os.write(1,b'x'*100000+b'\\nlast-output\\n'); "
        "os.write(2,b'last-error\\n'); sys.exit(2)",
    )
    plan = InstallPlan(steps=plan.steps * 2, upgrade=False, checked=2)
    output = {"stdout": "", "stderr": ""}
    outcome = run_plan(
        plan, attempts=1,
        on_output=lambda stream, text: output.__setitem__(stream, output[stream] + text),
    )
    assert not outcome.ok and len(outcome.steps) == 1
    assert len(output["stdout"]) > 100000
    assert len(outcome.steps[0].stdout) <= 16384
    assert outcome.steps[0].stdout.endswith("last-output")
    assert outcome.to_dict()["steps"][0]["stderr"] == "last-error"
    assert "failed (exit 2)" in output["stderr"]


@pytest.mark.parametrize("interactive", [False, pytest.param(True, marks=pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX PTY cleanup",
))])
def test_timeout_preserves_partial_errors_and_reaps_the_process(
    monkeypatch: pytest.MonkeyPatch, interactive: bool,
) -> None:
    processes = _observe_processes(monkeypatch)
    plan = _python_step(
        monkeypatch,
        "import sys,time; print('before-timeout',file=sys.stderr,flush=True); time.sleep(60)",
    )
    output: list[str] = []
    outcome = run_plan(
        plan, timeout_s=1, attempts=1, on_output=lambda stream, text: output.append(text), interactive=interactive,
    )
    assert not outcome.ok and outcome.steps[0].returncode == -1
    assert "before-timeout" in outcome.steps[0].stderr
    assert "timed out after 1s" in outcome.steps[0].stderr
    assert "before-timeout" in "".join(output)
    assert processes[0].poll() is not None


@pytest.mark.parametrize("interactive", [False, pytest.param(True, marks=pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX PTY cleanup",
))])
def test_interrupt_stops_the_child_without_retry(monkeypatch: pytest.MonkeyPatch, interactive: bool) -> None:
    processes = _observe_processes(monkeypatch)
    plan = _python_step(monkeypatch, "import time; print('ready',flush=True); time.sleep(60)")

    def interrupt(stream: str, text: str) -> None:
        if stream == "stdout" and "ready" in text:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_plan(plan, attempts=3, on_output=interrupt, interactive=interactive)
    assert processes[0].poll() is not None
    assert sum("-c" in process.args for process in processes) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process-group cleanup check")
def test_interrupt_also_stops_installer_descendants() -> None:
    child_pid: list[int] = []
    program = (
        "import subprocess,sys,time\n"
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
        "print(child.pid,flush=True)\n"
        "time.sleep(60)\n"
    )

    def interrupt(stream: str, text: str) -> None:
        if stream == "stdout":
            child_pid.append(int(text.strip()))
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_streaming([sys.executable, "-u", "-c", program], timeout=5, on_output=interrupt)
    assert child_pid
    stat = Path(f"/proc/{child_pid[0]}/stat")
    deadline = time.monotonic() + 2
    while True:
        try:
            state = stat.read_text().split(") ", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            # The child can be reaped between opening and reading /proc.
            break
        if state == "Z":
            break
        assert time.monotonic() < deadline, "installer descendant is still running"
        time.sleep(0.01)


def test_a_missing_executable_is_visible_and_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(InstallStep, "command", lambda self, **kwargs: ("osl-nonexistent-installer",))
    plan = InstallPlan(steps=(InstallStep(arguments=(), dists=("demo",)),), upgrade=False, checked=1)
    output: list[str] = []
    outcome = run_plan(plan, attempts=1, on_output=lambda stream, text: output.append(text))
    assert not outcome.ok
    assert "FileNotFoundError" in outcome.steps[0].stderr
    assert "FileNotFoundError" in "".join(output)


def test_a_dry_run_emits_nothing_and_starts_no_process(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _python_step(monkeypatch, "raise AssertionError('must not run')")
    output: list[str] = []
    result = run_plan(plan, dry_run=True, on_output=lambda stream, text: output.append(text))
    assert result.dry_run and result.steps == () and output == []


def test_boot_forwards_installer_output(monkeypatch: pytest.MonkeyPatch) -> None:
    from deps import session as module
    from deps.facts import probe

    plan = InstallPlan(steps=(InstallStep(arguments=("demo",), dists=("demo",)),), upgrade=False, checked=1)
    monkeypatch.setattr(module, "plan_install", lambda *args, **kwargs: plan)
    output: list[str] = []
    session = module.boot(
        module.RuntimeDepsCfg(install=True, deep=False, publish=False, attempts=1),
        facts=probe(deep=False),
        runner=lambda command, **kwargs: subprocess.CompletedProcess(command, 1, "", "test error"),
        on_output=lambda stream, text: output.append(text),
    )
    assert session.outcome is not None and not session.outcome.ok
    assert "test error" in "".join(output)


@pytest.mark.parametrize("check_only", [False, True])
@pytest.mark.parametrize("terminal,term", [(False, "xterm"), (True, "xterm"), (True, "dumb")])
def test_cli_enables_live_output_only_when_installing(
    check_only: bool, terminal: bool, term: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    from tools import deps as tool

    monkeypatch.setattr(sys.stderr, "isatty", lambda: terminal)
    monkeypatch.setenv("TERM", term)

    from deps.source_install import SourcePlan
    from pathlib import Path
    monkeypatch.setattr(tool, "plan_sources", lambda pins: SourcePlan(Path("."), ()))
    monkeypatch.setattr(tool, "source_blockers", lambda pins: ())

    def boot(cfg, *, on_output=None, interactive=False, recheck=None, dists=None):
        assert interactive == (not check_only and terminal and term != "dumb")
        assert cfg.install is not check_only
        if check_only:
            assert on_output is None
        else:
            assert on_output is not None
            on_output("stdout", "live progress\r")
            on_output("stderr", "live error\n")
            current = capsys.readouterr()
            assert "live progress\r" in current.out and "live error" in current.err
        return SimpleNamespace(ok=True, outcome=None, to_dict=lambda: {"ok": True})

    monkeypatch.setattr(tool, "boot", boot)
    target = tmp_path / "session.json"
    args = ["--renderers", "none", "--json", str(target)]
    if check_only:
        args.append("--check")
    assert tool.main(args) == 0
    assert json.loads(target.read_text())["ok"] is True


def test_cli_interrupt_returns_130(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    from tools import deps as tool

    def boot(*args, **kwargs):
        raise KeyboardInterrupt

    from deps.source_install import SourcePlan
    from pathlib import Path
    monkeypatch.setattr(tool, "plan_sources", lambda pins: SourcePlan(Path("."), ()))
    monkeypatch.setattr(tool, "source_blockers", lambda pins: ())
    monkeypatch.setattr(tool, "boot", boot)
    assert tool.main(["--renderers", "none"]) == 130
    assert "Interrupted" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTY rendering")
@pytest.mark.parametrize("interactive", [False, True])
def test_native_terminal_progress_is_forwarded_live_and_stored_without_ansi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interactive: bool,
) -> None:
    """A terminal-aware child draws a bar only when stderr is a terminal."""
    ack = tmp_path / "progress-seen"
    program = (
        "import os,sys,time; from pathlib import Path\n"
        "if sys.stderr.isatty():\n"
        " os.write(2,b'\\x1b[2K\\rdownload [====      ] 40%')\n"
        " end=time.monotonic()+5\n"
        " while not Path(sys.argv[1]).exists() and time.monotonic()<end: time.sleep(0.01)\n"
        " if not Path(sys.argv[1]).exists(): sys.exit(9)\n"
        " os.write(2,b'\\x1b[2K\\rdownload [==========] 100%\\n')\n"
        "else: print('plain download log',file=sys.stderr,flush=True)\n"
        "print('finished',file=sys.stderr,flush=True)\n"
    )
    plan = _python_step(monkeypatch, program, str(ack))
    seen: list[str] = []

    def receive(stream: str, text: str) -> None:
        seen.append(text)
        if "40%" in "".join(seen):
            ack.touch()

    result = run_plan(plan, attempts=1, on_output=receive, interactive=interactive)
    assert result.ok
    assert ack.exists() == interactive
    assert ("[==========] 100%" in "".join(seen)) == interactive
    assert ("plain download log" in "".join(seen)) is not interactive
    assert "finished" in result.steps[0].stderr
    assert "\x1b" not in result.steps[0].stderr


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_dependency_resolution_failure_stops_without_retrying(stream):
    calls = []
    waits = []
    output = []
    plan = InstallPlan(steps=(
        InstallStep(arguments=("isaaclab",), dists=("isaaclab",)),
        InstallStep(arguments=("later",), dists=("later",)),
    ))

    def run(argv, **kwargs):
        calls.append(argv)
        streams = {"stdout": "", "stderr": ""}
        streams[stream] = (
            "\x1b[31merror: No solution found when resolving dependencies\x1b[0m\n"
            "Because omniverseclient was not found in the package registry, "
            "your requirements are unsatisfiable.\n"
        )
        return subprocess.CompletedProcess(argv, 1, **streams)

    result = run_plan(plan, runner=run, sleeper=waits.append, attempts=3,
                      on_output=lambda stream, text: output.append(text))
    assert not result.ok and len(result.steps) == 1
    assert result.steps[0].attempts == 1 and len(calls) == 1
    assert waits == [] and "Retrying" not in "".join(output)
    assert "not retried" in "".join(output)

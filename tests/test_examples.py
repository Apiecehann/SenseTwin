"""Every tool has an example, and an example is one invocation that takes no shell parameters.

`AGENTS.md` states the rule: a tool a user runs has `examples/<name>/`, and the `run.sh` there is a single invocation in
which a parameter is written out with its value rather than left to a default. Runtime variation belongs in the config
passed beside it — named for what it configures, and in `examples/configs/` when several tools read the same one — and
not in an argument, which is what makes an example a *specification* of a run rather than a transcript of one.

Five things a scan can hold, and this holds them:

* **every tool is covered** — a tool being a file in `tools/` that runs something when executed, the same definition
  `tests/test_tool_help.py` uses;
* **an example is one command** — comments and line continuations aside, the file holds a single command line, so it
  cannot become a session log;
* **it takes no shell parameters** — no `$1`, `$@`, `$*` or `$#`: an example that needs to be told what to do has not
  said what the run is;
* **every parameter the tool has a value for is written out** — the invocation states the run and not a subset of it,
  with the flags that cannot appear (a group's second member, a flag another one refuses, one that ends the tool's job)
  the only omissions. `test_every_parameter_an_example_can_state_is_written_out` carries the rule in full.
* **a config file is not written out again** — the sheet an example names is where its variation lives, so a flag that
  states one of that sheet's own fields is the same setting twice.
  `test_a_setting_a_config_states_is_not_written_out_again` names each family.

One tool may have several examples when it has several jobs (`run_task.py` is a smoke run, a collection and an
evaluation), so the rule is enforced as coverage of the *tools*, not as one directory per tool.

Where a command needs something a reader produces first — a run directory, a dataset, a checkpoint — it names the
placeholder (`runs/<task>/<run>`), which is the form `docs/README.md` uses and `tests/test_run_paths.py` allows.

**The flag sets come from the parsers, not from the source.** A tool assembles its parser inside `main()`, and two of
them add six lens flags to theirs from `tools/lens_options.py`, so reading the tool's own file would report an example
that passes `--projection` as passing a flag its tool does not declare. The parser is reached the way
`tests/test_tool_help.py` reaches `--help` — by calling the tool — with `ArgumentParser.parse_args` intercepted, which
is one import per tool and no second interpreter.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
TOOLS = ROOT / "tools"

MAIN_GUARD = 'if __name__ == "__main__":'
"""The block that makes a file in `tools/` a tool rather than a module the tools share."""

INVOKED = re.compile(r"python tools/([A-Za-z_][A-Za-z0-9_]*)\.py")
"""How an example names the tool it runs."""

STORE_TRUE = re.compile(r'action="store_true"')
"""A boolean declared with one spelling, so the value it does not store cannot be written down at all."""

ADDS = re.compile(r"add_argument\(")
"""Where a flag's declaration begins, so the flag a `store_true` belongs to can be read back."""

NAME = re.compile(r'"(--[a-z0-9][a-z0-9-]*)"')
"""A flag's own name, inside the `add_argument` call that declares it."""

USED = re.compile(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)")
"""A flag an example passes."""

SHELL_PARAMETER = re.compile(r"\$[\d@*#]|\$\{")
"""A positional parameter or a parameter expansion: what an example may not depend on."""

EXIT_EARLY = ("--codes", "--list", "--plan", "--roots")
"""Flags that *end* a tool's job rather than configuring it [-], so an example never states one.

`--codes`, `--list` and `--roots` print what a tool can do and write nothing; `--plan` prints the commands a pipeline
*is* and runs none of them. An example is a run, so there is no value for one of these to write out.
"""
"""The flags that end the tool's job instead of configuring it [-].

`tools/deps.py --codes` lists the OSL-VER codes and `--roots` the framework's own requirements, and `--list` in
`tools/run_task.py` and `tools/run_plan.py` lists the registered task ids: each prints and exits, so a run never passes
one and "off" is not a value it has. Every other boolean answers two spellings, which is what lets an example write the
value out either way.
"""

USED = re.compile(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)")
"""A flag an example passes."""

SHELL_PARAMETER = re.compile(r"\$[\d@*#]|\$\{")
"""A positional parameter or a parameter expansion: what an example may not depend on."""


def _tools() -> set[str]:
    """Returns the name of every tool, taken from the files that run when executed."""
    return {path.stem for path in TOOLS.glob("*.py") if MAIN_GUARD in path.read_text(encoding="utf-8")}


def _scripts() -> list[Path]:
    """Returns every example script, sorted, as `examples/<name>/run.sh`."""
    return sorted(EXAMPLES.glob("*/run.sh"))


class _BuiltParser(BaseException):
    """Stops a tool the moment its parser is whole; `BaseException`, so no `except Exception` swallows it."""


@lru_cache(maxsize=None)
def _parser(name: str) -> argparse.ArgumentParser:
    """Returns one tool's own parser, by letting the tool build it and stopping it at `parse_args`.

    `parse_args` is the first moment the parser is complete — the lens flags `tools/lens_options.py` adds are in
    it, which its own file does not show — and the last moment before the tool does its work, so the call is
    intercepted rather than answered. The tool is called with no arguments, which is why nothing needs a GPU.
    """
    module = importlib.import_module(f"tools.{name}")
    holder: dict[str, argparse.ArgumentParser] = {}

    def capture(parser: argparse.ArgumentParser, *args: object, **kwargs: object) -> None:
        holder["parser"] = parser
        raise _BuiltParser

    original = argparse.ArgumentParser.parse_args
    saved = sys.argv
    argparse.ArgumentParser.parse_args = capture  # type: ignore[method-assign]
    sys.argv = [f"tools/{name}.py"]
    try:
        if "argv" in inspect.signature(module.main).parameters:
            module.main([])
        else:
            module.main()
    except _BuiltParser:
        pass
    finally:
        argparse.ArgumentParser.parse_args = original
        sys.argv = saved
    assert "parser" in holder, f"tools/{name}.py never parsed its arguments, so its parser was not read"
    return holder["parser"]


def _flags(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    """Returns every spelling a parameter answers to, to the action that declares it."""
    return {flag: action for action in parser._actions for flag in action.option_strings}


def _group(parser: argparse.ArgumentParser, action: argparse.Action) -> int | None:
    """Returns which mutually exclusive group an action belongs to, or `None` when it is in none."""
    for index, group in enumerate(parser._mutually_exclusive_groups):
        if action in group._group_actions:
            return index
    return None


def _states_a_value(action: argparse.Action) -> bool:
    """Whether the parameter holds something when nothing is passed, i.e. whether an example can write it out.

    A default of ``None``, ``''`` or ``[]`` is the parser saying "this run has none of it": the tool derives the
    value from the run, so the absence of the flag *is* the value and writing one in would be the change. A
    boolean is never in that position -- it has two spellings and so two values -- unless the tool leaves it to
    the run as well (`tools/diag_grasp.py --cuda-graph`, on the task's own resolution, and
    `tools/run_task.py --video`, on the mode's).
    """
    if isinstance(action, argparse._HelpAction):
        return False
    if not action.option_strings or action.option_strings[0] in EXIT_EARLY:
        return False
    if action.required:
        return True
    return not (action.default is None or action.default == "" or action.default == [])


def _commands(text: str) -> list[str]:
    """Returns the command lines a script holds; a command continued with a trailing backslash is one line."""
    commands: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not current and (not stripped or stripped.startswith("#")):
            continue
        current.append(stripped)
        if not stripped.endswith("\\"):
            commands.append(" ".join(current))
            current = []
    if current:
        commands.append(" ".join(current))
    return commands


def test_the_scan_reads_the_examples() -> None:
    """A scan that found nothing would pass, so its input is asserted rather than assumed."""
    scripts = _scripts()
    tools = _tools()
    assert len(scripts) > 15, f"the scan found only {len(scripts)} examples, so it is not reading examples/"
    assert len(tools) > 15, f"the scan found only {len(tools)} tools, so it is not reading tools/"


def test_every_tool_has_an_example() -> None:
    """A tool a user can run is a tool a reader can see run, so each one is named by at least one example."""
    covered: set[str] = set()
    for path in _scripts():
        covered |= set(INVOKED.findall(path.read_text(encoding="utf-8")))
    missing = sorted(_tools() - covered)
    assert not missing, "a tool has no example in examples/:\n" + "\n".join(missing)


@pytest.mark.parametrize("script", _scripts(), ids=lambda path: path.parent.name)
def test_an_example_is_one_invocation_that_takes_no_shell_parameters(script: Path) -> None:
    """One command line, no `$1`, and a tool that exists: the shape the rule asks for, checked per example."""
    relative = script.relative_to(ROOT).as_posix()
    commands = _commands(script.read_text(encoding="utf-8"))
    assert len(commands) == 1, f"{relative} holds {len(commands)} commands; an example is one invocation"
    command = commands[0]
    assert not SHELL_PARAMETER.search(command), f"{relative} reads a shell parameter: {command}"
    names = INVOKED.findall(command)
    assert names, f"{relative} runs no tool from tools/: {command}"
    for name in names:
        assert (TOOLS / f"{name}.py").exists(), f"{relative} runs tools/{name}.py, which is not there"


@pytest.mark.parametrize("script", _scripts(), ids=lambda path: path.parent.name)
def test_every_flag_an_example_passes_is_a_flag_its_tool_declares(script: Path) -> None:
    """An example is read by a person before it is run, so a flag that does not exist is a wrong instruction.

    Whether the tool then *runs* is what the example itself is for; this is about names. Both spellings of a
    boolean count, which is why the map is built from every option string the parser answers to.
    """
    relative = script.relative_to(ROOT).as_posix()
    command = _commands(script.read_text(encoding="utf-8"))[0]
    used = set(USED.findall(command))
    for name in INVOKED.findall(command):
        unknown = sorted(used - set(_flags(_parser(name))) - {"--help"})
        assert not unknown, f"{relative} passes {unknown} to tools/{name}.py, which does not declare them"


@pytest.mark.parametrize("script", _scripts(), ids=lambda path: path.parent.name)
def test_every_parameter_an_example_can_state_is_written_out(script: Path) -> None:
    """An example states the run, not a subset of it: every parameter it can write, it writes.

    Which parameters those are is `_states_a_value`: the ones the parser gives a value to, since a parameter
    whose default is *nothing* is one the tool derives from the run and whose absence is therefore the
    statement. Three kinds of flag cannot appear whatever the example wants, and each is named here rather than
    passed over:

    * one that ends the tool's job instead of configuring it (``EXIT_EARLY``);
    * a second member of a mutually exclusive group, which the parser refuses -- and if *no* member of an
      optional group is written, that is the run saying it uses none of them;
    * a flag another stated one refuses. `tools/train_task.py` refuses every flag that states the model once
      ``--model-config`` has stated it: one statement of one thing, not a parameter left out.
    """
    relative = script.relative_to(ROOT).as_posix()
    command = _commands(script.read_text(encoding="utf-8"))[0]
    used = set(USED.findall(command))

    for name in sorted(set(INVOKED.findall(command))):
        parser = _parser(name)
        flags = _flags(parser)
        stated = {flags[flag] for flag in used if flag in flags}
        wanted = [action for action in parser._actions if _states_a_value(action)]

        # A group is one statement with several spellings: the member the example writes is the statement, and the
        # others are the ones it could not have written. Read over every action in the group and not only the wanted
        # ones, because the member an example writes may be one with no value of its own (`run_task.py --task-config`
        # is `None` by default and it is the statement that retires `--task`).
        grouped = {_group(parser, action) for action in wanted}
        for index in [value for value in grouped if value is not None]:
            members = [action for action in parser._actions if _group(parser, action) == index]
            stated_in_group = [action for action in members if action in stated]
            assert len(stated_in_group) <= 1, (
                f"{relative} states {[a.option_strings[0] for a in stated_in_group]} in one mutually exclusive "
                f"group of tools/{name}.py, and a run states one of them"
            )
            if stated_in_group:
                wanted = [action for action in wanted if action not in members]

        if name == "train_task" and "--model-config" in used:
            from tools.train_task import MODEL_FLAGS

            wanted = [action for action in wanted if not (set(action.option_strings) & set(MODEL_FLAGS))]

        missing = sorted(action.option_strings[0] for action in wanted if action not in stated)
        assert not missing, (
            f"{relative} does not write out {missing}, which tools/{name}.py has a value for. An example is a "
            f"specification of a run: a reader must not have to look up what an omitted flag would have done"
        )


def _stated_by_a_config() -> dict[str, tuple[str, ...]]:
    """Returns the flags each config flag speaks for: the fields the file it names states too.

    The three config flags are the three a sheet is read with, and each has a family of flags that states what the
    sheet states. `tools/run_task.py` refuses any `--camera-*` beside `--sensor-config` (the check is in `main`, not
    an argparse group: the three camera flags are not exclusive with *each other*), and `tools/train_task.py` refuses
    every `MODEL_FLAGS` entry beside `--model-config`. A task file names its own task, which is the group
    `--task`/`--task-config` already is.

    The model's *sensor* side is not a family here, because it has no flag at all: which cameras the model reads and
    what reads each one is that file's `sensors:` block, so `MODEL_FLAGS` is the whole of what a model file can be
    restated by.
    """
    from tools.train_task import MODEL_FLAGS

    return {
        "--task-config": ("--task",),
        "--sensor-config": ("--camera-projection", "--camera-fov", "--camera-observe"),
        "--model-config": tuple(MODEL_FLAGS),
    }


@pytest.mark.parametrize("script", _scripts(), ids=lambda path: path.parent.name)
def test_a_setting_a_config_states_is_not_written_out_again(script: Path) -> None:
    """An example names a sheet or writes the flag, never both: one setting has one home.

    A run's variation is an edit to the file it names (`AGENTS.md`), and the flag beside it is the same setting
    written a second time -- which the tool refuses at run time. This is the scan saying no example asks for that
    refusal, so which of the two wins is never a question an example poses.
    """
    relative = script.relative_to(ROOT).as_posix()
    command = _commands(script.read_text(encoding="utf-8"))[0]
    used = set(USED.findall(command))

    for flag, restated in _stated_by_a_config().items():
        if flag not in used:
            continue
        twice = sorted(used & set(restated))
        assert not twice, (
            f"{relative} passes {flag} and writes {twice} beside it; the file states them, so the flag is the same "
            f"setting a second time. Which of the two would win is not something a run should have to know"
        )


def _one_spelling_booleans() -> dict[str, list[str]]:
    """Returns each tool's flags declared `store_true`, so the value they do not store cannot be written down."""
    found: dict[str, list[str]] = {}
    for path in sorted(TOOLS.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        if MAIN_GUARD not in source:
            continue
        names: list[str] = []
        for match in STORE_TRUE.finditer(source):
            window = source[source.rfind("add_argument(", 0, match.start()) : match.start()]
            names.extend(NAME.findall(window))
        if names:
            found[path.stem] = names
    return found


def test_a_boolean_answers_both_spellings() -> None:
    """A boolean has two values, so a flag an example has to state either way must be able to spell both.

    Declared `store_true`, a parameter can only ever be written as *on*, and the value an example wants has no
    form at all -- so the rule "each parameter written out with its value" would have a hole in it that no
    example could close. `argparse.BooleanOptionalAction` is what closes it. The four that end the tool's job
    (`EXIT_EARLY`) are the exception: a run never passes one, so there is no value to write.
    """
    found = _one_spelling_booleans()
    assert found, "the scan found no `store_true` declaration at all, so it is not reading tools/"
    declared = sorted({flag for names in found.values() for flag in names})
    assert declared == sorted(EXIT_EARLY), (
        f"{declared} are declared `store_true`, so an example cannot write out the value they do not have. A "
        f"boolean parameter answers both spellings (`argparse.BooleanOptionalAction`) unless it ends the tool's "
        f"job rather than configuring it, which is {list(EXIT_EARLY)}"
    )

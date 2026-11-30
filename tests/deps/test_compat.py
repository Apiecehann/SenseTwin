"""The names the declared Newton moved are put back before the vendored checkout reaches for them.

`deps/_compat.py` exists because this framework declares a Newton **newer** than the one the vendored Isaac Lab was
built against, and the checkout is read-only: `thrid-party/` is not this repository's to edit, so a move in the new
Newton is an `ImportError` — or an `AttributeError` on the first scene build — in a package nobody here owns. Two kinds
of move need two kinds of repair: a **rename**, where the object came back under a new spelling on another module and
the old name is simply set to it, and a **removal**, where it came back on the same class and the old name has to
forward, because the array is created per instance and a class-level copy of it would be `None` forever.

Three things are worth a test rather than a comment. *That the repair holds* — the retired and current spellings name
one object, and the descriptor forwards a write as well as a read. *When it runs* — the vendored package binds the
renamed names at its own module scope, so a bridge applied after the first `isaaclab*` import of the process has already
lost, and a fresh interpreter is the only place that order can be observed. And *that it does not guess* — a bridge
that invents a name Newton does not have turns a version drift into a puzzle about this file.

`tests/deps/test_newton_api.py` is the neighbouring scan: this file asks whether the bridge works, that one asks
whether a name the bridge does not know about has gone missing.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from deps import _compat

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

ROOT = Path(__file__).resolve().parents[2]

if not (ROOT / "thrid-party").is_dir():
    pytest.skip("the vendored checkout is not present, so there is nothing to bridge", allow_module_level=True)


def test_every_rename_names_the_same_object_under_both_spellings() -> None:
    """The bridge's whole justification: the retired name and the current one are one object, not a lookalike."""
    assert _compat.RENAMED, "the table is empty, so this test would pass without checking anything"
    _compat.apply()
    for row in _compat.RENAMED:
        carrier = _compat._resolve(row.carrier)
        source = _compat._resolve(row.source)
        assert hasattr(source, row.current), f"{row.source} no longer provides {row.current!r}"
        assert getattr(carrier, row.retired) is getattr(source, row.current)


def test_the_bridge_reports_what_it_put_back_and_reports_it_twice() -> None:
    """``apply`` is called from every import funnel, so a second call has to be a no-op that still answers."""
    first = _compat.apply()
    second = _compat.apply()
    assert first == second
    assert len(first) == len(_compat.RENAMED) + 2 * len(_compat.REMOVED) + len(_compat.RESTORED), (
        "one report per rename, one per restored name, and per removal a restored name and its "
        "attribute-frequency entry"
    )


def test_every_restored_name_is_a_call_to_the_thing_that_does_the_job_now() -> None:
    """A restored module attribute is a *call*, not an alias, so both ends of the row have to be callable.

    The forwarding itself is measured where it matters — a camera read goes through ``newton.geometry.refit_bvh_shape``
    on every frame, and ``tests/integration/test_camera_render.py`` is what fails when it does not reach the shape
    refit. What is asserted here is the part a rename row would get wrong: the replacement exists, the restored name is
    callable, and it answers to the retired spelling.

    A row with no ``source`` names a **method on the object the caller passes**, so what has to exist is that method on
    :class:`newton.Model` rather than a function in a module.
    """
    assert _compat.RESTORED, "the table is empty, so this test would pass without checking anything"
    _compat.apply()
    model = pytest.importorskip("newton").Model
    for row in _compat.RESTORED:
        carrier = _compat._resolve(row.carrier)
        if row.source:
            source = _compat._resolve(row.source)
            assert callable(getattr(source, row.function)), f"{row.source} no longer provides {row.function!r}"
        else:
            assert callable(getattr(model, row.function, None)), (
                f"newton.Model no longer provides {row.function!r}, which this row forwards to"
            )
        restored = getattr(carrier, row.retired, None)
        assert callable(restored), f"{row.carrier}.{row.retired} is not callable"
        assert restored.__name__ == row.retired


def test_a_retired_target_forwards_both_ways() -> None:
    """A removal is not a rename: the array exists per instance, so the retired name has to *forward*, not point.

    Read and write are both asserted because both are reached: ``ModelView.get_attribute`` reads the array and
    ``set_attribute`` writes into it, and Newton's own ``RemovedAttribute`` is a data descriptor precisely because a
    name that only reads is a name the vendored code would write into and lose.
    """
    for row in _compat.REMOVED:
        assert row.carrier == "newton.Control", "this case is written for the one class the table names"
    _compat.apply()
    control = newton.Control()
    for row in _compat.REMOVED:
        fresh = wp.zeros(3, dtype=wp.float32)
        setattr(control, row.current, fresh)
        assert getattr(control, row.retired) is fresh, f"{row.retired} does not read {row.current}"
        replacement = wp.ones(3, dtype=wp.float32)
        setattr(control, row.retired, replacement)
        assert getattr(control, row.current) is replacement, f"{row.retired} does not write {row.current}"


def test_a_retired_target_is_registered_under_the_frequency_of_the_name_it_forwards_to() -> None:
    """The second half of a removal, and the half that is not an attribute lookup at all.

    A model view resolves an attribute name twice — once by ``getattr`` on the source, and once through
    ``Model.get_attribute_frequency``, which is a dictionary lookup that raises ``KeyError`` for a name nobody
    registered. Registering it under any frequency other than the replacement's would describe a row width the array
    does not have.
    """
    _compat.apply()
    registry = newton.Model._CORE_ATTRIBUTE_SPECS
    for row in _compat.REMOVED:
        spec = registry.get(row.retired)
        assert spec is not None, f"{row.retired} is not registered, so get_attribute_frequency would raise"
        assert spec.alias_of == row.current
        assert spec.frequency == _compat._frequency_of(newton.Model, row.current)


def test_a_rename_whose_carrier_already_provides_the_name_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Newton that puts a name back is not overwritten by a bridge that thinks it knows better."""
    sentinel = object()
    carrier = pytest.importorskip("newton.solvers")
    monkeypatch.setattr(
        _compat,
        "RENAMED",
        (_compat.Renamed("newton.solvers", "ModelFlags", "newton", "ModelFlags", "test"),),
    )
    monkeypatch.setattr(_compat, "REMOVED", ())
    monkeypatch.setattr(_compat, "_APPLIED", None)
    monkeypatch.setattr(carrier, "ModelFlags", sentinel, raising=False)
    assert _compat.apply() == ()
    assert carrier.ModelFlags is sentinel


def test_a_rename_whose_new_name_is_gone_is_skipped_rather_than_guessed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The failure mode this guards: a bridge that sets ``None`` turns a version drift into a puzzle about this file.

    A Newton that has moved the name *again* leaves the vendored package's own ``ImportError`` — which names the module
    and the name it wanted — as the thing a reader sees. Setting a placeholder here would replace that with a
    ``TypeError`` from inside a solver, and this is the assertion that says which of the two this bridge chose.
    """
    monkeypatch.setattr(
        _compat,
        "RENAMED",
        (_compat.Renamed("newton.solvers", "SolverNotifyFlagsXX", "newton", "ModelFlagsXX", "test"),),
    )
    monkeypatch.setattr(_compat, "REMOVED", ())
    monkeypatch.setattr(_compat, "_APPLIED", None)
    assert _compat.apply() == ()


def test_the_vendored_manager_imports_in_a_process_that_only_used_the_seam() -> None:
    """The regression, in a fresh interpreter: nothing calls ``apply`` except the seam's own import funnels.

    In-process this would prove nothing — some other test in this worker has imported ``isaaclab`` already, and by then
    the vendored modules have bound their names. A subprocess is the only place the order is the one a run sees: import
    ``deps``, resolve an upstream symbol, and the vendored manager's own ``from newton.solvers import ...`` has to
    succeed, in a Newton where that name does not exist until the seam has run.
    """
    script = (
        "import newton.solvers as s\n"
        "assert not hasattr(s, 'SolverNotifyFlags'), 'this Newton still provides the retired name'\n"
        "from deps import resolve_symbol\n"
        "resolve_symbol('NewtonManager')\n"
        "assert s.SolverNotifyFlags is __import__('newton').ModelFlags\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"the seam did not bridge the stack:\n{result.stdout}\n{result.stderr}"

"""The tooling section of the declaration: what checks, builds and tests the framework.

Split out of :mod:`deps.pins`, which concatenates this tuple with the three beside it into the one table
:func:`deps.pins.declared_pins` returns. Declared like everything else, so that a missing one is a message
naming it rather than a collection error three modules away.
"""

from __future__ import annotations

from sensetwin.sim.install.pin_base import ANY, DOC, STACK, Pin, Tier, _f

_TOOL_PINS: tuple[Pin, ...] = (
    # ------------------------------------------------------------------------------------------------------------
    # Tools — what checks and tests the framework. Declared for the same reason as everything else: a missing one
    # should be a message naming it, not a collection error three modules away.
    # ------------------------------------------------------------------------------------------------------------
    Pin(
        dist="packaging",
        imports=("packaging",),
        source=STACK,
        why=(
            "isaaclab declares packaging, and this checker is built on it: version comparison, requirement parsing and "
            "marker evaluation are exactly what it is for, so the checker checks itself"
        ),
        carried="isaaclab",
        tier=Tier.TOOL,
        features=(
            _f("packaging.version", "Version", "comparing two versions, including local ones like 2.14.0+cu132"),
            _f("packaging.requirements", "Requirement", "parsing what an installed distribution declares"),
            _f("packaging.markers", "Marker", "deciding whether an extra or a platform applies"),
            _f("packaging.specifiers", "SpecifierSet", "deciding whether an installed version is inside a range"),
        ),
    ),
    Pin(
        dist="pytest",
        imports=("pytest",),
        source=ANY,
        why="the suite is this framework's gate; declared so that a missing runner is a message and not a stack trace",
        carried="isaaclab",
        tier=Tier.TOOL,
        features=(
            _f("pytest", "importorskip", "a closed-loop test skips itself where there is no CUDA device"),
            _f("pytest", "approx", "every measurement is asserted with a tolerance"),
        ),
    ),
    Pin(
        dist="pytest-xdist",
        imports=("xdist",),
        specifier=">=3.0",
        source=DOC,
        why=(
            "the suite's runner, and it is not a convenience: 'pytest.ini' declares 'required_plugins = "
            "pytest-xdist>=3.0' with 'addopts = -n 2 --dist loadscope', so with no xdist, pytest refuses to start at "
            "all. Measured in an environment built from this table: 'python -m pytest tests -q' exits 4 after 0.9 s "
            "with 'ERROR: Missing required plugins: pytest-xdist>=3.0' — the quick start's own last step, failing "
            "before a single test is collected. The runner's two workers, and why it is two rather than four, are "
            "`docs/01-dependencies` §7 and `pytest.ini` itself"
        ),
        tier=Tier.TOOL,
    ),
    Pin(
        dist="pytest-timeout",
        imports=("pytest_timeout",),
        specifier=">=2.4",
        source=DOC,
        why=(
            "the suite's bound on a test that never returns, which is a thing that happens here: `deps/ovrtx_renderer.py` "
            "routes a camera of the RTX path to the vendored `isaaclab_ov` backend, that backend renders through ovrtx's "
            "*synchronous* `step()`, and `step()` is `step_async().wait().fetch()` with `wait()` called without a "
            "timeout - which `ovrtx/_src/renderer.py` maps to `OVRTX_TIMEOUT_INFINITE`, 0xFFFFFFFFFFFFFFFF ns. An "
            "operation that never signals therefore parks the worker with no error and no end, and the bounded call the "
            "same library offers (`wait(timeout_ns=...)`, `timeout_ns=0` to poll) is the one thing that call site does "
            "not use: no environment variable and no config reaches it. Measured on this box before the bound existed - a "
            "2-worker `python -m pytest tests -q` sat at 97% for 20 minutes with one worker at 1308 s of CPU and 8.1 GB "
            "RSS and the GPU at 97%, its main thread in `ovrtx/_src/bindings.py:1145 wait_op` under "
            "`tests/integration/test_renderer_backends.py`. `pytest.ini` names it in `required_plugins` with "
            "`timeout = 600` and `timeout_method = thread`; that method is the load-bearing half, because a signal "
            "handler cannot run while the main thread is inside a native call, while this one dumps every thread's stack "
            "and calls `os._exit(1)` - and because that exit skips the flush of its own dump, `faulthandler_timeout = "
            "300` sits below it so the stack is in the log before the worker dies. `docs/01-dependencies` §7 and "
            "`pytest.ini` itself"
        ),
        tier=Tier.TOOL,
    ),
    Pin(
        dist="tensorboard",
        imports=("tensorboard",),
        source=ANY,
        why="UMI training curves: per-update noise loss and learning rate, with checkpoint-aware event resumption",
        tier=Tier.TOOL,
        features=(
            _f("torch.utils.tensorboard", "SummaryWriter", "write training scalars and flush event files"),
            _f("tensorboard.backend.event_processing.event_accumulator", "EventAccumulator", "read recorded curves"),
        ),
    ),
    Pin(
        dist="usd-exchange",
        imports=("usdex.core",),
        specifier=">=2.2.2,<3",
        source=STACK,
        why=(
            "both model converters require >=2.2.2; the reviewed converter runtime uses the 2.x API and "
            "its bundled USD 25.05. It lives in a separate environment, never beside simulation usd-core"
        ),
        carried="urdf-usd-converter",
        tier=Tier.STACK,
        environment="model-converters",
    ),
)

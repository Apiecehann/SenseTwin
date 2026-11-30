"""A failed scene must not leave a simulation or model callbacks for the next task."""

from types import SimpleNamespace

import pytest

from deps import scene_lifecycle


@pytest.fixture
def stack(monkeypatch):
    state = SimpleNamespace(sim=None, stage=None, cleared=0, physics_closed=0, callbacks={1: "existing"})

    class Physics:
        _callbacks = state.callbacks
        _sim = None

        @classmethod
        def deregister_callback(cls, identifier):
            cls._callbacks.pop(identifier, None)

        @classmethod
        def close(cls):
            state.physics_closed += 1
            cls._sim = None
            cls._callbacks.clear()

    class Context:
        @staticmethod
        def instance():
            return state.sim

        @staticmethod
        def clear_instance():
            state.cleared += 1
            Physics.close()
            state.sim = None
            state.stage = None

    class Stage:
        @staticmethod
        def get_current_stage():
            return state.stage

        @staticmethod
        def close_stage():
            state.stage = None

    monkeypatch.setattr(scene_lifecycle, "_stack", lambda: (Context, Physics, Stage))
    return state, Context, Physics


def test_an_existing_simulation_is_refused_without_disposing_it(stack):
    state, _context, _physics = stack
    existing = state.sim = object()
    env = SimpleNamespace()
    with pytest.raises(RuntimeError, match="One live simulation"):
        with scene_lifecycle.scene_construction(env):
            pytest.fail("a second environment began building into the first")
    assert state.sim is existing
    assert state.cleared == 0
    assert state.callbacks == {1: "existing"}
    assert env._is_closed


def test_failure_before_a_simulation_removes_both_new_model_and_ready_callbacks(stack):
    state, _context, _physics = stack
    env = SimpleNamespace()
    failure = ValueError("invalid sensor configuration")
    with pytest.raises(ValueError) as raised:
        with scene_lifecycle.scene_construction(env):
            state.callbacks.update({2: "model_init", 3: "physics_ready"})
            raise failure
    assert raised.value is failure
    assert state.callbacks == {1: "existing"}
    assert state.cleared == 0


def test_failure_after_scene_build_releases_it_and_allows_the_next_build(stack):
    state, _context, physics = stack
    env = SimpleNamespace()
    failure = ValueError("invalid task spec")
    with pytest.raises(ValueError) as raised:
        with scene_lifecycle.scene_construction(env):
            env._is_closed = False
            env.scene = object()
            env.action_manager = object()
            env.sim = state.sim = SimpleNamespace(physics_manager=physics)
            state.stage = object()
            raise failure
    assert raised.value is failure
    assert state.sim is None and state.stage is None
    assert not hasattr(env, "scene")
    assert not hasattr(env, "action_manager")
    assert env._is_closed
    assert state.cleared == 1
    with scene_lifecycle.scene_construction(SimpleNamespace()):
        state.sim = object()
    assert state.sim is not None


def test_failure_inside_context_initialization_releases_the_unpublished_context(stack):
    state, _context, physics = stack
    with pytest.raises(ValueError, match="physics initialization"):
        with scene_lifecycle.scene_construction(SimpleNamespace()):
            state.stage = object()
            physics._sim = SimpleNamespace(physics_manager=physics)
            state.callbacks[2] = "new"
            raise ValueError("physics initialization")
    assert state.stage is None
    assert physics._sim is None
    assert state.physics_closed == 1
    assert state.cleared == 0


def test_cleanup_failure_is_attached_without_replacing_the_construction_error(stack, monkeypatch):
    state, context, _physics = stack

    def failed_close():
        raise RuntimeError("renderer teardown")

    monkeypatch.setattr(context, "clear_instance", failed_close)
    failure = ValueError("original construction error")
    with pytest.raises(ValueError) as raised:
        with scene_lifecycle.scene_construction(SimpleNamespace()):
            state.sim = object()
            state.stage = object()
            state.callbacks[2] = "new"
            raise failure
    assert raised.value is failure
    assert "renderer teardown" in failure.__notes__[0]
    assert state.stage is None
    assert state.callbacks == {1: "existing"}


def test_a_successful_construction_keeps_its_simulation_and_callbacks(stack):
    state, _context, _physics = stack
    env = SimpleNamespace()
    with scene_lifecycle.scene_construction(env):
        state.sim = object()
        state.callbacks[2] = "live"
        env._is_closed = False
    assert state.sim is not None
    assert state.callbacks[2] == "live"
    assert state.cleared == 0
    assert not env._is_closed


def test_an_existing_unpublished_context_is_not_owned_by_a_new_constructor(stack):
    state, _context, physics = stack
    partial = physics._sim = SimpleNamespace(physics_manager=physics)
    with pytest.raises(RuntimeError, match="One live simulation"):
        with scene_lifecycle.scene_construction(SimpleNamespace()):
            pytest.fail("construction overwrote an existing partial context")
    assert physics._sim is partial
    assert state.physics_closed == 0
    assert state.callbacks == {1: "existing"}

"""Exercise both headless loops with a real CPU string receiver."""

from types import SimpleNamespace as NS

import pytest

from sensetwin.envs.sim2real_bench import collector_runtime as collect
from sensetwin.envs.sim2real_bench import harness_run as preview
from sensetwin.envs.sim2real_bench import strict_audio
from sensetwin.envs.sim2real_bench.strict_recording import replay
from tests.envs.test_a05_strings import calibration, context, set_pose
from tests.envs.test_benchmark_strict_audio import environment


class Controller:
    failure = "unreachable pick"
    failed = False

    def __init__(self, ctx):
        self.seed = ctx.seed

    def step(self, ctx):
        ctx.phase = "pick"
        self.failed = self.seed == 0


class Scene(dict):
    benchmark_entity_names = ()


@pytest.fixture
def bench(monkeypatch):
    task = NS(
        task_id="retry", duration_s=1 / 30, controller_factory=Controller,
        check_success=lambda ctx: (True, {}),
    )
    env = environment(context())

    def reset(seed, env_ids):
        ctx = context()
        mic = env.scene["audio_mic"]
        ctx.scene = env.scene = Scene(ctx.scene, audio_mic=mic)
        ctx.seed = seed
        ctx.task = task
        ctx.custom_events = []
        ctx.fill_fraction = 0.
        ctx.ep_spec = NS(to_meta_dict=dict)
        env.context = lambda index: ctx

    def advance(render):
        ctx = env.context(0)
        for step in range(1, 9):
            set_pose(ctx, .004, .02 * step)
            ctx.on_contact_substep(ctx, step / 240)
            env.sim.step += 1

    env.reset = reset
    env.advance = advance
    env.settle = lambda steps, **kwargs: None
    env.enable_contact_audio = lambda: None
    env.drain_contact_work = list
    env.drain_contact_audio = lambda: ([], 0.)
    env.contact_forces = lambda: dict(pair={}, pad={})
    env.sim2real_contract = {}
    env._tactile_type = lambda: "none"
    audit = NS(motion=NS(sample=str), finish=lambda passed, metrics: passed)
    for module in (collect, preview):
        monkeypatch.setattr(module, "EpisodeAudit", lambda ctx: audit)
    monkeypatch.setattr(collect, "render_metadata", lambda *a, **kw: {})
    monkeypatch.setattr(collect, "sensed_specs", lambda *a, **kw: {})
    return env, strict_audio.configure(task, calibration)


def assert_failure(result):
    assert not result["success"]
    assert result["metrics"] == dict(
        controller_failed=True, step=0, phase="pick",
        reason=Controller.failure,
    )


def test_collection_retry(bench, tmp_path):
    count, attempts, results = collect.run_collection_variant(
        *bench, need=1, variant_id=0, base_seed=0, max_attempts_per_ep=2,
        out_dir=tmp_path, driver_dir=tmp_path, writer=None, headless=True,
        pc_points=0, tactile_type="none", record_tactile=False,
    )
    assert (count, attempts) == (1, 2)
    assert_failure(results[0])
    assert results[0]["saved_idx"] is None
    assert results[1]["success"] and results[1]["seed"] == 1
    assert replay(tmp_path / "ep_0000_strict.npz").pressure.any()


def test_preview_retry(bench, tmp_path):
    def run(seed):
        return preview.execute_preview(
            *bench, output=tmp_path, headless=True, seed=seed,
            tactile_type="none", observer=None, layout=None, max_steps=1,
        )

    path = tmp_path / "strict_audio.npz"
    failed = run(0)
    assert_failure(failed)
    assert failed["state"].total_steps == 0
    assert not path.exists()
    assert run(1)["success"]
    assert replay(path).pressure.any()


def test_success_requires_coverage(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(strict_audio, "publish", lambda env, ctx: None)
    with pytest.raises(ValueError, match="incomplete microphone read"):
        preview.execute_preview(
            *bench, output=tmp_path, headless=True, seed=1,
            tactile_type="none", observer=None, layout=None, max_steps=1,
        )
    assert not (tmp_path / "strict_audio.npz").exists()


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("persist", [False, True])
def test_independent_options(bench, tmp_path, monkeypatch, verify, persist):
    env, task = bench
    task = strict_audio.configure(
        task, calibration, verify=verify, persist=persist,
    )
    calls = []
    original = strict_audio.Recording.blocks

    def counted(recording, samples):
        calls.append(samples)
        return original(recording, samples)

    monkeypatch.setattr(strict_audio.Recording, "blocks", counted)
    report = preview.execute_preview(
        env, task, output=tmp_path, headless=True, seed=1,
        tactile_type="none", observer=None, layout=None, max_steps=1,
    )
    assert report["success"]
    assert calls == ([1600] if verify else [])
    assert (tmp_path / "strict_audio.npz").exists() == persist
    key = "strict_audio_verified"
    assert report["metrics"].get(key, False) is verify


def test_reject_before_write(bench, tmp_path, monkeypatch):
    env, task = bench
    task = strict_audio.configure(task, calibration, verify=True)

    def corrupt(recording, samples):
        return recording.pressure + 1

    monkeypatch.setattr(strict_audio.Recording, "blocks", corrupt)
    with pytest.raises(ValueError, match="pressure replay"):
        collect.run_collection_variant(
            env, task, need=1, variant_id=0, base_seed=1,
            max_attempts_per_ep=1, out_dir=tmp_path, driver_dir=tmp_path,
            writer=None, headless=True, pc_points=0, tactile_type="none",
            record_tactile=False,
        )
    assert not list(tmp_path.iterdir())

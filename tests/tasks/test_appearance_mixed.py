"""Mixed cameras share draws, not surface indices (docs/04-hardware §9.1)."""

from types import SimpleNamespace as N
import pytest
import torch
import tasks.env_appearance as appearance


@pytest.mark.parametrize("explicit_generator", [False, True])
def test_stage_and_tracer_are_both_updated_without_advancing_randomness_twice(
    monkeypatch, explicit_generator
):
    writes = {}

    class Env(appearance._AppearanceDraw):
        pass

    env = Env()
    env.num_envs = 1
    env._appearance_cfg = N(sky=None)
    env._appearance = object()
    env._paint_targets = {"object": 2}
    env._texture_targets = {}
    env._stage_paint_targets = {"object": 17}
    env._stage_texture_targets = {}
    env._sky_rows = ()
    env._stage = N(stage=object(), paths={17: "/World/Object"}, rows=())
    env._stage_views = ()
    env.scene = N(sim=N(render_context=N(reset_transform_cadence=lambda: None)))

    def sample(cfg, targets, *, worlds, generator):
        return [
            N(
                index=targets["object"],
                colour=(float(torch.rand((), generator=generator)), 0.0, 0.0),
            )
        ]

    monkeypatch.setattr(appearance, "sample_paint", sample)
    monkeypatch.setattr(appearance, "sample_texture", lambda *a, **kw: [])
    monkeypatch.setattr(
        appearance,
        "write_stage_paint",
        lambda stage, states, paths: writes.update(stage=states[0]),
    )
    monkeypatch.setattr(
        appearance, "write_paint", lambda model, states: writes.update(tracer=states[0])
    )
    monkeypatch.setattr(appearance, "write_sky", lambda *a: None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        generator = torch.Generator().manual_seed(42) if explicit_generator else None
        expected = torch.Generator().manual_seed(42)
        colour = float(torch.rand((), generator=expected))
        next_value = float(torch.rand((), generator=expected))
        env.draw_appearance(generator=generator)
        assert writes["stage"].index == 17
        assert writes["tracer"].index == 2
        assert writes["stage"].colour == writes["tracer"].colour == (colour, 0.0, 0.0)
        assert float(torch.rand((), generator=generator)) == next_value

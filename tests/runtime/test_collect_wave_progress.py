"""Collection-wave progress output regression."""

from __future__ import annotations

from types import SimpleNamespace

from scripts.collect_wave import CollectionSession, CollectWave


def test_collect_wave_progress_uses_imported_time(capsys) -> None:
    session = CollectionSession(
        args=SimpleNamespace(max_steps=30),
        env=SimpleNamespace(),
        cfg=SimpleNamespace(),
        specs={},
        ep_recorder=SimpleNamespace(after_step=lambda *_args: None),
        controller=SimpleNamespace(last_phase="place"),
        trial_plan=SimpleNamespace(),
        num_envs=1,
        target_eps=1,
        started_at=0.0,
    )
    wave = CollectWave(session, ((0, 0),), 0)

    wave.commit(
        actions=None,
        capture=SimpleNamespace(forces_n=(1.25,)),
        _result=None,
        step=29,
    )

    output = capsys.readouterr().out
    assert "[sensetwin.collect] wave 0" in output
    assert "F0=1.25N" in output

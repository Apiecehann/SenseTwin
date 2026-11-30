from runtime.profiling import LoopProfile


def test_wall_intervals_and_phase_simulation_time_are_distinct():
    times = iter([10., 11., 13., 17.])
    p = LoopProfile(1 / 30, clock=lambda: next(times))
    p.interval("controller")
    p.interval("physics")
    p.phase("grip")
    p.phase("grip")
    p.phase("travel")
    result = p.summary()
    assert result["wall_s"] == 7.
    assert result["components_wall_s"] == {"controller": 1., "physics": 2.}
    assert result["phases"]["grip"] == {"steps": 2, "simulation_s": 2 / 30}

"""Resource-summary regressions for the Sonic-Collide benchmark."""
from scripts.benchmark_sonic_collide import _summary


def test_resource_summary_ignores_absent_gpu_samples():
    samples = [{"cpu_percent": 10.0}, {"cpu_percent": None},
               {"utilization_percent": 25.0}]
    assert _summary(samples, "cpu_percent") == {
        "mean": 10.0, "max": 10.0, "samples": 1}
    assert _summary(samples, "memory_used_mib") is None
    assert _summary(samples, "utilization_percent")["max"] == 25.0

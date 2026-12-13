"""CPU-only checks for concise FP32 benchmark timing reports."""
import pytest

from benchmark_radiation_fp32_reporting import (
    _time_unit,
    format_timing_summary,
)


def _stats(median, iqr, minimum, maximum):
    return dict(median=median, iqr=iqr, minimum=minimum, maximum=maximum)


def _stage(median64, median32, iqr64=8.0, iqr32=7.0, orders=None):
    fp64 = dict(gpu_ms=_stats(median64, iqr64, median64 - 9.0,
                              median64 + 11.0))
    if orders is not None:
        fp64["speedup_orders"] = orders
    fp32 = dict(gpu_ms=_stats(median32, iqr32, median32 - 8.0,
                              median32 + 10.0))
    return dict(fp64=fp64, fp32=fp32, speedup=median64 / median32)


def _report():
    gain = _stage(41.8, 2.86, iqr64=0.8, iqr32=0.04,
                  orders=[14.2, 15.0])
    gain["fp64"]["gpu_ms"] = _stats(41.8, 0.8, 40.8, 52.8)
    gain["fp32"]["gpu_ms"] = _stats(2.86, 0.04, 2.78, 2.94)
    return dict(
        geometry=_stage(87.3, 95.3, orders=[0.90, 0.94]),
        gain_readout=gain,
        full_chain=_stage(131.7, 100.4, orders=[1.28, 1.36]),
    )


def test_time_units_follow_magnitude_boundaries():
    assert _time_unit(9.99e-7) == (1.0e6, "ns")
    assert _time_unit(1.0e-6) == (1.0e3, "µs")
    assert _time_unit(9.99e-4) == (1.0e3, "µs")
    assert _time_unit(1.0e-3) == (1.0, "ms")
    assert _time_unit(0.999) == (1.0, "ms")
    assert _time_unit(1.0) == (1.0e-3, "s")


@pytest.mark.parametrize("median_ms, unit", [
    (0.0005, "ns"), (0.5, "µs"), (500.0, "ms"), (1500.0, "s"),
])
def test_summary_selects_units_for_each_stage(median_ms, unit):
    report = _report()
    report["geometry"] = _stage(median_ms, median_ms * 1.1,
                                iqr64=0.0, iqr32=0.0)
    assert f"Moving geometry ({unit};" in format_timing_summary(report)


def test_summary_uses_noise_aware_milliseconds():
    text = format_timing_summary(_report())
    assert "Moving geometry (ms; median [IQR], min–max):" in text
    assert "FP64: 87 [8] 78–98 ms" in text
    assert "FP32: 95 [7] 87–105 ms" in text
    assert "speedup 0.92x (observed 0.90–0.94x across orders)" in text


def test_summary_retains_small_stage_precision():
    text = format_timing_summary(_report())
    assert "Gain/readout (ms; median [IQR], min–max):" in text
    assert "FP64: 41.8 [0.8] 40.8–52.8 ms" in text
    assert "FP32: 2.86 [0.04] 2.78–2.94 ms" in text


def test_summary_labels_unavailable_speedup_range_as_point_estimate():
    report = _report()
    del report["geometry"]["fp64"]["speedup_orders"]
    text = format_timing_summary(report)
    assert "speedup 0.92x (point estimate/noisy)" in text

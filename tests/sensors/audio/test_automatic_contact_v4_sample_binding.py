"""Control-sample ownership across accumulation, runtime and artifact IO."""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_io import (
    save_automatic_contacts,
)
from tests.sensors.audio.automatic_contact_reader_fixtures import (
    load_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_model import PairImpactRun
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)
from tests.sensors.audio.automatic_contact_fixtures import batch, contact
from tests.sensors.audio.test_automatic_contact_apply import cfg
from tests.sensors.audio.test_automatic_contact_v4_io import (
    _capture, _impact, _read, _rewrite, _summary,
)


def _accumulated_run(**changes):
    values = vars(_impact())
    values.pop("sample_index")
    values.update(changes)
    return SimpleNamespace(**values)


@dataclass(frozen=True)
class _Batch:
    sample_index: int
    capture_sequence: int
    time_s: float
    duration_s: float
    shape_labels: tuple = ("A.shape", "B.shape")
    body_labels: tuple = ("A", "B")
    pair_summaries: tuple = ()
    pair_impact_runs: tuple = ()


class _Recorder:
    def __init__(self, batches):
        self._batches = list(batches)

    def read(self, manager, time_s, duration_s):
        return self._batches.pop(0)

    def read_acoustic_summary(self, time_s):
        runs = (
            _accumulated_run(first_positive_substep=0, peak_substep_index=1),
            _accumulated_run(first_positive_substep=2, peak_substep_index=2),
        )
        return SimpleNamespace(
            summaries=(_summary(),), impact_runs=runs, overflowed=False,
            dropped_impact_runs=0, dropped_contact_rows=0)

    def reset(self):
        pass

    def close(self):
        pass


def _capture_runtime_episode():
    batches = tuple(
        _Batch(sample, sequence, (offset + 1) * 0.02, 0.02)
        for offset, (sample, sequence) in enumerate(
            ((7, 100), (8, 200), (9, 300))))
    runtime = AutomaticContactRuntime(cfg(), _Recorder(batches))
    captured = []
    for item in batches:
        captured.append(runtime.capture(None, item.time_s, item.duration_s))
    runtime.close()
    return captured


def test_runtime_binds_multiple_runs_to_each_batch_and_roundtrips(tmp_path):
    captured = _capture_runtime_episode()
    assert [item.sample_index for item in captured] == [7, 8, 9]
    assert [[run.sample_index for run in item.pair_impact_runs]
            for item in captured] == [[7, 7], [8, 8], [9, 9]]
    assert [[run.first_positive_substep for run in item.pair_impact_runs]
            for item in captured] == [[0, 2], [0, 2], [0, 2]]

    from tests.sensors.audio.automatic_contact_v4_fixtures import (
        legacy_motion,
    )
    io_batches = []
    for item in captured:
        restored = batch(item.sample_index, (contact(),),
                         sequence=item.capture_sequence, time_s=item.time_s)
        restored.pair_summaries = item.pair_summaries
        restored.pair_impact_runs = item.pair_impact_runs
        restored.member_motion = legacy_motion(item.pair_summaries)
        io_batches.append(restored)
    path = tmp_path / "sample-binding.sensetwin"
    save_automatic_contacts(cfg(), io_batches, path)
    artifact = load_automatic_contacts(path)
    expected = tuple(run for item in captured for run in item.pair_impact_runs)
    assert tuple(run for item in artifact.batches
                 for run in item.pair_impact_runs) == expected
    assert [item.sample_index for item in artifact.batches] == [7, 8, 9]


def test_audio_impact_sample_index_remains_mandatory():
    values = vars(_impact())
    values.pop("sample_index")
    with pytest.raises(TypeError, match="sample_index"):
        PairImpactRun(**values)


def test_load_run_overflow_names_impact_run_capacity(tmp_path):
    settings = cfg()
    settings.impact_run_capacity = 2
    item = _capture()
    item.pair_impact_runs += (
        _impact(first_positive_substep=1, peak_substep_index=2),)
    path = tmp_path / "run-capacity.sensetwin"
    save_automatic_contacts(settings, (item,), path)
    manifest, arrays = _read(path)
    manifest["cfg"]["impact_run_capacity"] = 1
    _rewrite(path, manifest=manifest, arrays=arrays)
    message = "pair_impact_runs count exceeds impact_run_capacity"
    with pytest.raises(ValueError, match=message):
        load_automatic_contacts(path)

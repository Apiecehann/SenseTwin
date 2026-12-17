"""Extraction contracts for seeds, arrays, evidence, and channel metadata."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.extraction.channels import (
    compile_generic_channels,
)
from sensetwin.sensors.audio.pbr_engine.extraction.contact_meter import (
    _compress_heavy_load,
    _deterministic_physical_seed,
)
from sensetwin.sensors.audio.pbr_engine.extraction.dsp import (
    _causal_hold_to_48k,
)
from sensetwin.sensors.audio.pbr_engine.extraction.evidence_paths import (
    _find_evidence_files,
    _resolve_verified_driver_path,
)
from sensetwin.sensors.audio.pbr_engine.extraction.materials import (
    _deep_merge_contact_materials,
)


def test_physical_seed_depends_on_material_identity():
    s1 = _deterministic_physical_seed(("rigid_impact", "hardwood", "steel"))
    s2 = _deterministic_physical_seed(("rigid_impact", "hardwood", "steel"))
    s3 = _deterministic_physical_seed(("rigid_impact", "aluminum", "steel"))
    assert s1 == s2 and s1 != s3


def test_legacy_positional_seed_ignores_arguments():
    # Legacy positional signature ignores duration/telemetry args
    assert _deterministic_physical_seed(
        1.0, 48000, 0.5
    ) == _deterministic_physical_seed(9.0, 432000, 99.0)


def _non_finite_time():
    """Time array with a NaN sample."""
    return np.array([0.0, np.nan]), np.array([1.0, 1.0]), 480


def _non_monotonic_time():
    """Time array that steps backwards."""
    return np.array([0.1, 0.05]), np.array([1.0, 1.0]), 480


def _mismatched_lengths():
    """Value array shorter than the time array."""
    return np.array([0.0, 0.1]), np.array([1.0]), 480


@pytest.mark.parametrize(
    "malformed",
    [_non_finite_time, _non_monotonic_time, _mismatched_lengths],
    ids=["non-finite-time", "non-monotonic-time", "mismatched-lengths"],
)
def test_causal_hold_rejects_malformed_input(malformed):
    times, values, n_samples = malformed()
    with pytest.raises(ValueError):
        _causal_hold_to_48k(times, values, n_samples)


def test_compress_heavy_load_rejects_nonpositive_knee():
    with pytest.raises(ValueError):
        _compress_heavy_load(np.array([10.0]), knee_n=0.0)


def test_channel_compiler_keeps_bare_material_whole():
    # The bare string must not be iterated into single characters
    out = compile_generic_channels(
        {"scene_channels": [("slide", "steel")]}, {}
    )
    assert out == [("slide", ("steel",))]


def test_variant_matching_requires_exact_name(tmp_path):
    (tmp_path / "AA_states.npz").write_bytes(b"wrong")
    (tmp_path / "A_states.npz").write_bytes(b"right")
    ev = _find_evidence_files(
        tmp_path, {"evidence_dir": tmp_path, "variant": "A"}
    )
    assert Path(ev["states_npz"]).name == "A_states.npz"


def test_driver_path_requires_matching_sha256(tmp_path):
    drv = tmp_path / "drv.npz"
    drv.write_bytes(b"payload")
    good_sha = hashlib.sha256(b"payload").hexdigest()
    assert _resolve_verified_driver_path(
        tmp_path, {"driver": str(drv), "driver_sha256": good_sha}
    ) == drv
    with pytest.raises(ValueError):
        _resolve_verified_driver_path(
            tmp_path, {"driver": str(drv), "driver_sha256": "0" * 64}
        )


def test_contact_override_keeps_unspecified_keys():
    base = {"*/Rail/*": {"mu_sliding": 0.4, "kd": 120.0, "ke": 1e5}}
    over = {"*/Rail/*": {"mu_sliding": 0.15}}
    merged = _deep_merge_contact_materials(base, over)
    assert merged["*/Rail/*"]["mu_sliding"] == 0.15
    assert merged["*/Rail/*"]["kd"] == 120.0
    assert merged["*/Rail/*"]["ke"] == 1e5

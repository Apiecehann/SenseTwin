"""Check that the pre-action audit cannot accept same-packet leakage or stale features."""

import pytest
import numpy as np

from scripts import verify_twin26_audio as audit


@pytest.mark.parametrize("offset", [0, 1])
def test_audit_accounts_for_real_prior_packet(offset):
    pcm = np.random.default_rng(62).normal(0, 0.01, 1600 * (7 + offset)).astype("f")
    original = pcm.copy()
    features = audit.pre_action_mel(pcm)[offset:]
    checks = audit.check_boundaries(pcm, features, offset)
    assert [x["step"] for x in checks] == [0, 3, 5]
    assert checks[0]["first_forbidden_pcm"] == 1600 * offset
    np.testing.assert_array_equal(pcm, original)
    with pytest.raises(ValueError, match="Stored Mel"):
        audit.check_boundaries(pcm, features[::-1], offset)


def test_boundary_probe_rejects_noncausal_transform(monkeypatch):
    def same_packet(pcm):
        return pcm[::1600]

    pcm = np.zeros(1600 * 6, dtype="f")
    monkeypatch.setattr(audit, "pre_action_mel", same_packet)
    with pytest.raises(ValueError, match="future sample"):
        audit.check_boundaries(pcm, same_packet(pcm), 0)


def test_boundary_probe_requires_sensitivity(monkeypatch):
    pcm = np.zeros(1600 * 6, dtype="f")
    monkeypatch.setattr(audit, "pre_action_mel", lambda x: np.zeros(6))
    with pytest.raises(ValueError, match="ignores the next"):
        audit.check_boundaries(pcm, np.zeros(6), 0)

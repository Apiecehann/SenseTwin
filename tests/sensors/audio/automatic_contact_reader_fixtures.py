"""Test-only materialization of bounded replay readers."""
from sensetwin.sensors.audio.automatic_contact_model import PairAcousticSummary
from zipfile import ZipFile
import json

import pytest

from sensetwin.sensors.audio.automatic_contact_io import (
    AutomaticContactArtifact, open_automatic_contacts,
)


def load_automatic_contacts(path):
    reader = open_automatic_contacts(path)
    return AutomaticContactArtifact(
        reader.cfg, tuple(reader.iter_batches()), reader.manifest)


def open_recorded_capture(path):
    """Check rejection of obsolete recordings before running replay cases."""
    with ZipFile(path) as archive:
        version = json.loads(archive.read("manifest.json"))["schema_version"]
    if version in (4, 5):
        with pytest.raises(ValueError, match="schema_version"):
            open_automatic_contacts(path)
        return None
    return open_automatic_contacts(path)


def _summary(**changes):
    values = dict(
        world=0, shape0=0, shape1=1, substep_count=4, occupied_substeps=3,
        first_occupied_substep=0, last_occupied_substep=2,
        longest_absent_substeps=1, normal_impulse_ns=0.2,
        tangential_impulse_ns=(0.1, -0.2, 0.3), friction_work_j=0.01,
        slip_distance_m=0.02, first_closing_speed_m_s=1.5,
        first_midpoint_world_m=(1.0, 2.0, 3.0),
        first_normal_a_to_b=(0.0, 0.0, 1.0), occupancy_packed_bits=0b111,
        rolling_work_j=0.0, spin_work_j=0.0, slip_speed_m_s=0.0,
        rolling_speed_rad_s=0.0, spin_speed_rad_s=0.0)
    values.update(changes)
    return PairAcousticSummary(**values)

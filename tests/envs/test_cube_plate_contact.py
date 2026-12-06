"""The cube-in-plate family's contact model, pinned where the defect was."""

from __future__ import annotations

from sensetwin.envs.cube_plate.assets import CONTACT_DIMENSION_BODIES, HYDROELASTIC_BODIES, OBJECT_NAMES
from sensetwin.envs.kit import TABLE_BODY
from sensetwin.sensors.tactile.contact import FINGER_BODIES


def test_both_pads_and_both_objects_take_hydroelastic_contact() -> None:
    for name in (*FINGER_BODIES, *OBJECT_NAMES):
        assert name in HYDROELASTIC_BODIES, name


def test_the_table_takes_hydroelastic_contact_so_the_plate_has_a_support() -> None:
    # A point contact cannot carry the plate: its cylinder's narrow phase against the table's box returns one point,
    # measured at 0.00 N under a 0.22 kg disc, and the disc then leaves the table untouched and falls through it.
    assert TABLE_BODY in HYDROELASTIC_BODIES


def test_contact_dimension_still_covers_both_objects() -> None:
    assert tuple(CONTACT_DIMENSION_BODIES) == OBJECT_NAMES

"""The bank fingerprint of every shape, before and after its scene move.

``BEFORE`` is the legacy body compiler's answer at the commit that starts the
scene migration. A parity family must reproduce it exactly; a family that
moves must record its new fingerprint in ``AFTER`` together with the physical
reason and the stage that repays the difference. A moved fingerprint is a
debt, not a new standard: ``golden_v4`` remains the intended sound.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

BEFORE = {
    'closed_hollow_box': {
        "modes": 11,
        "labels": {'cavity': 1, 'frame': 2, 'plate_11': 1, 'plate_12': 1,
                   'plate_13': 1, 'plate_21': 1, 'plate_22': 1, 'plate_23': 1,
                   'plate_31': 1, 'plate_32': 1},
        "first_hz": 958.795502,
        "last_hz": 7664.575033,
        "first_mass": 0.013015244,
        "max_rt60": 0.007077164,
        "pickup_max": 0.05196525,
        "gain_max": 8.371841256,
    },
    'fixed_wall': {
        "modes": 12,
        "labels": {'plate': 12},
        "first_hz": 81.961172,
        "last_hz": 1297.449039,
        "first_mass": 1.0,
        "max_rt60": 1.694418206,
        "pickup_max": 1.043644675,
        "gain_max": 27.798193023,
    },
    'flat_plate': {
        "modes": 12,
        "labels": {'plate': 12},
        "first_hz": 239.44136,
        "last_hz": 2089.598051,
        "first_mass": 0.03,
        "max_rt60": 0.54120293,
        "pickup_max": 0.179233278,
        "gain_max": 4.092459658,
    },
    'flat_table': {
        "modes": 12,
        "labels": {'plate': 12},
        "first_hz": 1427.252832,
        "last_hz": 12845.275489,
        "first_mass": 0.03,
        "max_rt60": 0.019786746,
        "pickup_max": 0.072168784,
        "gain_max": 47.223198639,
    },
    'isotropic_plate': {
        "modes": 12,
        "labels": {'plate': 12},
        "first_hz": 548.943397,
        "last_hz": 5291.814347,
        "first_mass": 0.03,
        "max_rt60": 0.185344564,
        "pickup_max": 0.072168784,
        "gain_max": 8.190567277,
    },
    'open_cyl_vessel': {
        "modes": 14,
        "labels": {'air_column': 1, 'axial_shell': 5, 'floor': 2,
                   'shell': 5, 'wall_junction': 1},
        "first_hz": 254.706601,
        "last_hz": 10531.77145,
        "first_mass": 0.011451105,
        "max_rt60": 7.978784122,
        "pickup_max": 0.056483457,
        "gain_max": 32.712845536,
    },
    'orthotropic_plate': {
        "modes": 12,
        "labels": {'plate': 12},
        "first_hz": 239.44136,
        "last_hz": 2089.598051,
        "first_mass": 0.03,
        "max_rt60": 0.54120293,
        "pickup_max": 0.072168784,
        "gain_max": 4.092459658,
    },
    'porous_mat': {
        "modes": 4,
        "labels": {'compression': 4},
        "first_hz": 92.311498,
        "last_hz": 184.622997,
        "first_mass": 0.06,
        "max_rt60": 0.012117122,
        "pickup_max": 0.244948974,
        "gain_max": 4.430893815,
    },
    'solid_block': {
        "modes": 32,
        "labels": {'axial': 2, 'bend': 9, 'torsion': 3, 'weyl': 18},
        "first_hz": 5352.180241,
        "last_hz": 17873.008825,
        "first_mass": 0.06,
        "max_rt60": 0.01729553,
        "pickup_max": 0.082218756,
        "gain_max": 25.205512148,
    },
    'solid_cylinder': {
        "modes": 5,
        "labels": {'rod_axial': 1, 'rod_bend': 4},
        "first_hz": 397.505707,
        "last_hz": 8439.494726,
        "first_mass": 0.06,
        "max_rt60": 10.996258009,
        "pickup_max": 0.201346817,
        "gain_max": 0.386120937,
    },
    'solid_sphere': {
        "modes": 2,
        "labels": {'spheroidal': 2},
        "first_hz": 9885.590881,
        "last_hz": 15630.4916,
        "first_mass": 0.06,
        "max_rt60": 0.00683198,
        "pickup_max": 0.25,
        "gain_max": 28.249484029,
    },
    'stair_tread': {
        "modes": 8,
        "labels": {'surface_wave': 4, 'tread_bend': 4},
        "first_hz": 1509.310498,
        "last_hz": 17841.083866,
        "first_mass": 0.06,
        "max_rt60": 0.006462406,
        "pickup_max": 0.181873992,
        "gain_max": 113.23831545,
    },
    'thin_bowl_shell': {
        "modes": 11,
        "labels": {'axial_shell': 5, 'axisymmetric': 1, 'shell': 5},
        "first_hz": 792.301157,
        "last_hz": 13921.658906,
        "first_mass": 0.06,
        "max_rt60": 3.699835119,
        "pickup_max": 0.147599759,
        "gain_max": 17.133012209,
    },
    'wire_rack': {
        "modes": 5,
        "labels": {'rod_axial': 1, 'rod_bend': 4},
        "first_hz": 198.826382,
        "last_hz": 8439.494726,
        "first_mass": 0.06,
        "max_rt60": 0.799418728,
        "pickup_max": 0.164213428,
        "gain_max": 0.091776515,
    },
}

# Filled by each family's migration commit when its fingerprint moves.
AFTER: dict[str, dict] = {
    "porous_mat": BEFORE["porous_mat"],
    "solid_block": BEFORE["solid_block"],
    "solid_sphere": BEFORE["solid_sphere"],
    "stair_tread": BEFORE["stair_tread"],
    "wire_rack": BEFORE["wire_rack"],
    "solid_cylinder": BEFORE["solid_cylinder"],
    "thin_bowl_shell": BEFORE["thin_bowl_shell"],
    "flat_table": BEFORE["flat_table"],
    "isotropic_plate": BEFORE["isotropic_plate"],
    "orthotropic_plate": BEFORE["orthotropic_plate"],
    "closed_hollow_box": {
        "modes": 36,
        "labels": {'plate_11': 6, 'plate_12': 6, 'plate_13': 6,
                   'plate_14': 2, 'plate_21': 6, 'plate_22': 6,
                   'plate_23': 2, 'plate_31': 2},
        "first_hz": 934.33151,
        "last_hz": 7693.477337,
        "first_mass": 1.0,
        "max_rt60": 0.007498201,
        "pickup_max": 6.215527704,
        "gain_max": 83.152775863,
    },
    "fixed_wall": {
        "modes": 12,
        "labels": {'plate': 12},
        "first_hz": 81.961172,
        "last_hz": 1297.449039,
        "first_mass": 1.0,
        "max_rt60": 1.672140029,
        "pickup_max": 1.043644675,
        "gain_max": 27.798193023,
    },
    "open_cyl_vessel": {
        "modes": 13,
        "labels": {'air_column': 1, 'axial_shell': 5, 'floor': 1,
                   'shell': 5, 'wall_junction': 1},
        "first_hz": 351.034663,
        "last_hz": 10531.80427,
        "first_mass": 1.0,
        "max_rt60": 20.308673361,
        "pickup_max": 7.207824286,
        "gain_max": 750.607803575,
    },
}

# shape -> why the scene's answer differs from the legacy body bank.
REASON: dict[str, str] = {
    "fixed_wall": (
        "the wall scene assembles its decay from the element's material loss "
        "and its face radiation; a wall with no stated table has no foot to "
        "pump, while the legacy resonator normalized the gain after adding a "
        "foot-transmission term to every wall. Frequencies, mass and drive "
        "match; only the decay differs, by 1.3 percent."
    ),
    "closed_hollow_box": (
        "the scene states six panels sharing one cavity, so every panel has "
        "its own bending families: 36 coordinates at one clamped-edge or "
        "simply supported set instead of the family's one struck panel with "
        "eight orders, one sealed-lid/cavity pair and two frame beams. The "
        "mass is the graph's unit modal mass because the scene's bank is the "
        "body's bank. The frame is absent because the legacy rows were a "
        "partition of the strike force, not a member: the plate element's "
        "bases vanish on the rim, so no junction there can carry work."
    ),
    "open_cyl_vessel": (
        "the scene is the whole bank: five non-axisymmetric floor rim "
        "harmonics restore the wall ring family, the polar floor aperture and "
        "coherent wall/air gains replace the legacy radiation normalization, "
        "and the bank keeps unit modal mass with physical port rows."
    ),
}

# shape -> the stage whose work settles the difference: it repays the binding
# or carries the move into that stage's baseline.
REPAY: dict[str, str] = {
    "fixed_wall": "S2", "closed_hollow_box": "S2", "open_cyl_vessel": "S2",
}


def fingerprint(bank) -> dict:
    """The stable observables of one body bank, for a migration record."""
    return {
        "modes": int(len(bank.frequency_hz)),
        "labels": dict(sorted(Counter(bank.labels).items())),
        "first_hz": round(float(bank.frequency_hz[0]), 6)
        if len(bank.frequency_hz) else 0.0,
        "last_hz": round(float(bank.frequency_hz[-1]), 6)
        if len(bank.frequency_hz) else 0.0,
        "first_mass": round(float(bank.mass_kg[0]), 9)
        if len(bank.mass_kg) else 0.0,
        "max_rt60": round(float(np.max(bank.rt60_s)), 9)
        if len(bank.rt60_s) else 0.0,
        "pickup_max": round(
            float(np.max(np.abs(bank.per_event_pickup_gains))), 9
        ) if bank.per_event_pickup_gains.size else 0.0,
        "gain_max": round(float(np.max(np.abs(bank.radiation_gain))), 9)
        if bank.radiation_gain.size else 0.0,
    }









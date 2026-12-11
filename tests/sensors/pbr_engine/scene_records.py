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


def _h3_rt60(shape, value):
    return {**BEFORE[shape], "max_rt60": value}


# Filled by each family's migration commit when its fingerprint moves.
AFTER: dict[str, dict] = {
    "porous_mat": _h3_rt60("porous_mat", 0.012117115),
    "solid_block": {
        "modes": 32,
        "labels": {'axial': 2, 'bend': 9, 'torsion': 3, 'weyl': 18},
        "first_hz": 4281.744193, "last_hz": 18633.899812,
        "first_mass": 0.06, "max_rt60": 0.022357134,
        "pickup_max": 0.077381245, "gain_max": 25.205512148,
    },
    "solid_sphere": _h3_rt60("solid_sphere", 0.003404037),
    "stair_tread": _h3_rt60("stair_tread", 0.001197987),
    "wire_rack": _h3_rt60("wire_rack", 0.799090286),
    "solid_cylinder": _h3_rt60("solid_cylinder", 10.083494859),
    "thin_bowl_shell": {
        "modes": 9,
        "labels": {'axial_shell': 3, 'axisymmetric': 1, 'shell': 5},
        "first_hz": 792.301157, "last_hz": 19539.171004,
        "first_mass": 0.0092672, "max_rt60": 3.681400983,
        "pickup_max": 0.085132165, "gain_max": 17.133012209,
    },
    "flat_table": _h3_rt60("flat_table", 0.028997286),
    "isotropic_plate": _h3_rt60("isotropic_plate", 0.189138846),
    "orthotropic_plate": {
        "modes": 12,
        "labels": {'plate': 12},
        "first_hz": 239.66537, "last_hz": 2106.31642,
        "first_mass": 0.03, "max_rt60": 0.541616841,
        "pickup_max": 0.072168784, "gain_max": 4.088973959,
    },
    "flat_plate": {
        "modes": 12,
        "labels": {'plate': 12},
        "first_hz": 239.66537, "last_hz": 2106.31642,
        "first_mass": 0.03, "max_rt60": 0.541616841,
        "pickup_max": 0.179249976, "gain_max": 4.088973959,
    },
    "closed_hollow_box": {
        "modes": 36,
        "labels": {'plate_11': 6, 'plate_12': 6, 'plate_13': 6,
                   'plate_14': 2, 'plate_21': 6, 'plate_22': 6,
                   'plate_23': 2, 'plate_31': 2},
        "first_hz": 938.370267, "last_hz": 8506.882222,
        "first_mass": 1.0, "max_rt60": 0.007488929,
        "pickup_max": 6.216398516, "gain_max": 113.228272285,
    },
    "fixed_wall": {
        "modes": 12,
        "labels": {'plate': 12},
        "first_hz": 81.909274, "last_hz": 1285.756358,
        "first_mass": 1.0, "max_rt60": 1.900517274,
        "pickup_max": 1.056891225, "gain_max": 13.887875441,
    },
    "open_cyl_vessel": {
        "modes": 13,
        "labels": {'air_column': 1, 'axial_shell': 5, 'floor': 1,
                   'shell': 5, 'wall_junction': 1},
        "first_hz": 351.034652, "last_hz": 10531.83709,
        "first_mass": 1.0, "max_rt60": 20.359851755,
        "pickup_max": 7.20782426, "gain_max": 750.610268034,
    },
}

# shape -> why the scene's answer differs from the legacy body bank.
_H3_RT60 = (
    "H3 coherent far-field radiation damping changes max_rt60 only; "
    "frequencies, mass, drive and gain match."
)
_PLATE_H3 = (
    "the shear-axis revision corrects L-T/L-R transverse shear; "
    + _H3_RT60
)
_SOLID_H3 = (
    "the shear-axis revision corrects bending and torsional shear planes; "
    + _H3_RT60
)
REASON: dict[str, str] = {
    "fixed_wall": (
        "H1 recomputes wall face gains against SurfaceAperture; H3 changes "
        "max_rt60. Frequencies, mass and drive match. The no-table wall has "
        "no foot to pump, unlike the legacy foot-normalized gain."
    ),
    "closed_hollow_box": (
        "six panels sharing one cavity replace the legacy struck panel, "
        "lid/cavity pair and frame beams; the graph keeps unit modal mass. "
        + _H3_RT60
    ),
    "open_cyl_vessel": (
        "the whole-bank floor rim and coherent wall/air aperture replace the "
        "legacy normalization with physical port rows; axial shell inertia "
        "uses its half-wave mean square. " + _H3_RT60
    ),
    "thin_bowl_shell": (
        "H2 axial=pi*r/H with sin(pi*z/H) and ring thickness removes two "
        "axial_shell modes: 11->9; cap-lobe area integrals align body and "
        "graph inertia, pickup and decay. " + _H3_RT60
    ),
    "flat_plate": _PLATE_H3,
    "orthotropic_plate": _PLATE_H3,
    "solid_block": _SOLID_H3,
    "porous_mat": _H3_RT60,
    "flat_table": _H3_RT60,
    "isotropic_plate": _H3_RT60,
    "solid_cylinder": _H3_RT60,
    "solid_sphere": _H3_RT60,
    "stair_tread": _H3_RT60,
    "wire_rack": _H3_RT60,
}

# S2 repays the binding or carries each approved H1/H2/H3 move into baseline.
REPAY = {name: "S2" for name in AFTER if AFTER[name] != BEFORE[name]}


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


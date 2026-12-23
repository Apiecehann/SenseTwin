"""Shared A05 endpoint conversion and offline acoustic playback."""

from operator import index

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.numeric import numeric

from .aud05_capture import STRIDE, load, require
from .aud05_sensing import BLADE, ORIGIN, speaking_segment


def project(rows, frame):
    nut, saddle = speaking_segment()
    params = [*BLADE, *ORIGIN, *nut, *saddle, *frame]
    return numeric(401, params, rows, 3 * len(rows)).reshape(-1, 3)


def interpolate(tip_m, angles_rad, model, *, zero=None, stride=STRIDE):
    """Expand adjacent physical endpoints, excluding the opening sample."""
    angles = np.asarray(angles_rad)
    require(angles.ndim == 1, "expected shaft angle vector")
    require(len(angles) > 1, "need adjacent endpoints")
    require(np.shape(tip_m) == (len(angles), 3), "invalid blade track")
    stride = index(stride)
    require(stride > 0, "invalid stride")
    active = model.pick.string
    wire = model.strings[active]
    count = len(model.strings)
    origin = angles[0] if zero is None else zero
    params = (
        stride, count, active, origin, wire.length_m,
        wire.axial_rigidity_n, model.tension_n_rad,
    )
    size = (len(angles) - 1) * stride * (count + 3)
    rows = np.column_stack((tip_m, angles))
    samples = numeric(400, params, rows, size).reshape(-1, count + 3)
    return samples[:, 3:], samples[:, :3]


def offline(path, factory, *, block_size=4800, replace=False):
    """Render in order without a robot or live receiver."""
    width = index(block_size)
    require(width > 0, "expected positive offline block size")
    archive = load(path)
    model = archive.bind(factory, replace)
    wire = model.driven()
    rows = archive.data["rows"]
    frame = model.pick.node, wire.spans
    session = model.recorder(project(rows[:1], frame)[0], retain=False)
    total = (len(rows) - 1) * STRIDE
    for start in range(0, total, width):
        stop = min(total, start + width)
        first, offset = divmod(start, STRIDE)
        last = (stop + STRIDE - 1) // STRIDE
        window = rows[first:last + 1]
        tips = project(window, frame)
        nuts, track = interpolate(tips, window[:, 7], model,
                                  zero=rows[0, 7])
        span = slice(offset, offset + stop - start)
        yield session.render(start, nuts[span], track[span])

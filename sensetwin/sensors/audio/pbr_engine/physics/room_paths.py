"""Build signed, directed wave and specular arrivals."""
from dataclasses import dataclass

import numpy as np

from ..core.constants import C_AIR, SR
from .exterior import require

# Four length-33 boxcars. Their fourth power suppresses derivative leakage.
_BOX = np.ones(33) / 33
_PAIR = np.convolve(_BOX, _BOX)
LOW = np.convolve(_PAIR, _PAIR)
LATENCY = len(LOW) // 2
FULL = np.zeros_like(LOW)
FULL[LATENCY] = 1
HIGH = FULL - LOW


@dataclass(frozen=True)
class Arrival:
    direction: np.ndarray
    length: float
    taps: np.ndarray


def _visible(query, panels, starts, ends):
    hits = np.asarray(query(panels, starts, ends))
    require(hits.shape == (len(starts),), "invalid query count")
    require(hits.dtype.kind == "i", "expected signed hit indices")
    valid = (hits >= -1) & (hits < len(panels))
    require(valid.all(), "invalid panel index")
    return hits == -1


def _direct(src, mic, panels, query):
    delta = src - mic
    r = np.linalg.norm(delta)
    require(r > 0, "coincident monopole and microphone")
    clear = _visible(query, panels, src[None], mic[None])
    band = FULL if clear[0] else LOW
    return Arrival(delta / r, r, band / r)


def _patches(src, mic, panel, pitch, panels, query):
    cells, area = panel.cells(pitch)
    start = np.broadcast_to(src, cells.shape)
    end = np.broadcast_to(mic, cells.shape)
    visible = _visible(query, panels, start, cells)
    visible &= _visible(query, panels, cells, end)
    return cells[visible], area


def _waves(src, mic, panel, pitch, panels, query):
    a, b = panel.offset(src), panel.offset(mic)
    require(a * b != 0, "source or listener on supporting plane")
    factor = panel.reflection if a * b > 0 else -1.
    cells, area = _patches(src, mic, panel, pitch, panels, query)
    r = np.linalg.norm(cells - src, axis=1)
    s = np.linalg.norm(cells - mic, axis=1)
    weight = factor * area * abs(b) / (2 * np.pi * r * s**2)
    pressure = np.append(LOW, 0)
    derivative = np.diff(LOW, prepend=0, append=0) * SR / C_AIR
    for i, cell in enumerate(cells):
        taps = weight[i] * (pressure / s[i] + derivative)
        yield Arrival((cell - mic) / s[i], r[i] + s[i], taps)


def _images(src, panels, depth, path=()):
    if not depth:
        return
    for panel in filter(lambda p: _allowed(p, path), panels):
        image = panel.mirror(src)
        route = (*path, (panel, image))
        yield route
        yield from _images(image, panels, depth - 1, route)


def _allowed(panel, path):
    return panel.reflection and (not path or panel is not path[-1][0])


def _bounce_points(path, src, mic):
    points = [mic]
    for panel, image in reversed(path):
        t, bounce = panel.intersection(image, points[-1])
        if not np.isfinite(t):
            return None
        points.append(bounce)
    return np.array([*points, src])


def _reflection_band(path):
    return HIGH if len(path) == 1 else FULL


def _echo(path, src, mic, panels, query):
    points = _bounce_points(path, src, mic)
    if points is None:
        return
    if not _visible(query, panels, points[:-1], points[1:]).all():
        return
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    require(lengths.min() > 1e-9, "degenerate reflection")
    band = _reflection_band(path)
    gain = np.prod([p.reflection for p, _ in path]) / lengths.sum()
    yield Arrival(delta[0] / lengths[0], lengths.sum(), band * gain)


def arrivals(src, mic, panels, pitch, order, query):
    yield _direct(src, mic, panels, query)
    for panel in panels:
        yield from _waves(src, mic, panel, pitch, panels, query)
    for path in _images(src, panels, order):
        yield from _echo(path, src, mic, panels, query)

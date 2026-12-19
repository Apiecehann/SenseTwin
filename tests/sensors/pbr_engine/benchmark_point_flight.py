"""Run python -m tests.sensors.pbr_engine.benchmark_point_flight on CPU."""

from time import perf_counter

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics import point_flight as flight
from sensetwin.sensors.audio.pbr_engine.render.point_motion import _arrivals


def fixture(speed):
    rng = np.random.default_rng(17)
    pose = np.zeros((101, 7))
    pose[:, 6] = 1.
    pose[:, 1] = speed * np.arange(101) / SR
    modes = np.arange(1, 9) * 500.
    states = rng.normal(size=(2, 8, 100))
    motion = states[0] + 1j * states[1]

    def packet():
        points = rng.normal(size=(256, 3)) * .02
        gains = rng.normal(size=(8, 256))
        nodes = flight._Nodes(points, gains, pose)
        return flight.Emission(0, motion, modes, modes * .01, (nodes,))

    mics = {i: np.tile([.23, .04 * i, 0.], (101, 1)) for i in range(2)}
    packets = tuple(packet() for _ in range(4))
    return {(0, i): () for i in mics}, packets, 25, mics


def measure(args):
    start = perf_counter()
    pressure, pending = _arrivals(*args)
    ms = (perf_counter() - start) * 1000
    samples = {k: v.tobytes() for k, v in pressure.items()}
    retained = {k: tuple(map(id, v)) for k, v in pending.items()}
    return ms, (samples, retained)


def benchmark(speed):
    args = fixture(speed)
    _, reference = measure(args)
    runs = [measure(args) for _ in range(15)]
    assert all(result == reference for _, result in runs)
    median = np.median([ms for ms, _ in runs])
    print(f"{speed} m/s, median of 15 warm runs {median:.3f} ms")


if __name__ == "__main__":
    benchmark(0.)
    benchmark(.15)

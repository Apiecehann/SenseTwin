"""Check an independent drive and expose aligned offline observations."""

import argparse
from dataclasses import dataclass
import json

import numpy as np

from .audio_publication import require
from .physical_archive import replay


@dataclass(frozen=True)
class Observation:
    frame: object
    samples: slice
    values: np.ndarray


def observe(drive, render, rate):
    """Use one stateful renderer for every frame, including silence.

    The renderer receives the full Frame and a half-open sample slice.
    Keep generated variants separate from the immutable drive.
    """
    for frame in drive:
        span = frame.samples(rate)
        block = np.asarray(render(frame, span))
        require(len(block) == span.stop - span.start,
                f"wrong sample count at frame {frame.index}")
        require(np.isfinite(block).all(), f"nonfinite frame {frame.index}")
        yield Observation(frame, span, block)


def inspect(path):
    intervals = contacts = 0
    with replay(path) as drive:
        for frame in drive:
            for candidate in frame.candidates:
                intervals += len(candidate.motion)
                contacts += _count(candidate.motion)
        return dict(
            task=drive.scene["task"].item(), seed=drive.scene["seed"].item(),
            frames=drive.count, intervals=intervals, contacts=contacts,
            digest=drive.digest, outcome=drive.outcome,
        )


def _count(motion):
    return sum(len(part.impulses.shape0) for part in motion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    print(json.dumps(inspect(parser.parse_args().path), sort_keys=True))


if __name__ == "__main__":
    main()

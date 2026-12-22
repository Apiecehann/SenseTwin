"""Select episode observers for 3d tasks."""

from .benchmark_scoring import Tracker


def make_tracker(ctx):
    return Tracker()

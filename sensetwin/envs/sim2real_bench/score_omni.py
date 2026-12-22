"""Select episode observers for omni tasks."""

from .benchmark_scoring import Tracker


def make_tracker(ctx):
    return Tracker()

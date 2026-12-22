"""Select episode observers for tac tasks."""

from .benchmark_scoring import Tracker


def make_tracker(ctx):
    return Tracker()

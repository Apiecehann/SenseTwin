"""Reusable native moving-distance plans with explicit CPU reference access."""
from __future__ import annotations

from .radiation_budget import Budget


class PreparedMovingDistance:
    """Reuse receiver, bracket and pose work across surface node blocks."""

    def __init__(self, batch, track, receiver, current_receiver, times,
                 base, sample_rate, minimum_distance, ratios, travel,
                 plan_bytes):
        self.batch = batch
        self.track = track
        self.receiver = receiver
        self.current_receiver = current_receiver
        self.times = times
        self.base = base
        self.sample_rate = sample_rate
        self.minimum_distance = minimum_distance
        self.ratios = ratios
        self.travel = travel
        self.plan_bytes = plan_bytes

    def distance(self, points):
        request = self._request(points)
        if request is None:
            raise self._failure("native job request is unsupported or invalid")
        distance = self.batch.moving_distance(
            *request, sample_rate=self.sample_rate,
            minimum_distance=self.minimum_distance)
        if distance is None:
            raise self._failure("native executor rejected the geometry")
        return distance

    def distance_many(self, points_list):
        """Render every valid block together or fail without CPU fallback."""
        requests = [self._request(points) for points in points_list]
        if not requests:
            return []
        if any(request is None for request in requests):
            raise self._failure("native job request is unsupported or invalid")
        results = self.batch.moving_distances(
            requests, sample_rate=self.sample_rate,
            minimum_distance=self.minimum_distance)
        return self._checked_results(results)

    def _checked_results(self, results):
        results = list(results)
        if any(distance is None for distance in results):
            raise self._failure("native executor rejected the geometry")
        return results

    @staticmethod
    def _failure(reason):
        return RuntimeError(
            f"moving radiation geometry backend=native device=cpu "
            f"failed; reason={reason}")

    def _request(self, points):
        from .radiation_moving_geometry_warp import (
            _block_budget, _checked_budget, _current_distance, _positions,
        )

        points = _positions(points, "points")
        host = self.plan_bytes + _block_budget(points, self.times)
        _checked_budget(Budget(host=host), "native")
        current = _current_distance(
            points, self.current_receiver, self.minimum_distance)
        if current is None:
            return None
        return (self.track, points, self.receiver, self.times, current,
                self.ratios, self.travel)

    def fallback(self, points):
        """Explicit CPU reference; production dispatch never calls this."""
        from .posed_geometry import _TrackGeometry
        from .radiation_geometry_warp import cpu_tracked_distance

        reference = _TrackGeometry(
            self.base.pose, self.times, self.receiver, self.sample_rate)
        return cpu_tracked_distance(
            points, self.receiver, self.times, lambda _values: self.receiver,
            self.sample_rate, reference,
            minimum_distance=self.minimum_distance)

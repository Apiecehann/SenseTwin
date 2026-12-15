"""Race coverage for benchmark worker queue completion."""
from queue import Empty
from types import SimpleNamespace

from scripts.benchmark_sonic_collide_worker import wait_for_payload


def test_payload_readable_after_exit_observation_is_received():
    payload = {"ok": True}
    calls = []

    class Queue:
        def get(self, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise Empty
            return payload

    process = SimpleNamespace(is_alive=lambda: False, exitcode=0)
    received, elapsed, timed_out = wait_for_payload(
        Queue(), process, 0.0, 10.0, lambda: 1.0)
    assert received is payload
    assert elapsed == 1.0
    assert not timed_out
    assert calls == [0.1, 0.0]

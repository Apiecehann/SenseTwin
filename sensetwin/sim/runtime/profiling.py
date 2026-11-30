"""Host wall-time intervals and controller phase counts (docs/08-runtime §1.5)."""
from collections import defaultdict
import time


class LoopProfile:
    def __init__(self, control_dt, clock=time.perf_counter):
        self.control_dt = float(control_dt)
        self.clock = clock
        self.started = clock()
        self.mark = self.started
        self.wall = defaultdict(float)
        self.phases = defaultdict(int)

    def interval(self, name):
        now = self.clock()
        self.wall[name] += now - self.mark
        self.mark = now

    def phase(self, name):
        self.phases[str(name)] += 1

    def summary(self):
        return {
            "clock": "host monotonic; asynchronous CUDA work charged at synchronization",
            "wall_s": self.clock() - self.started,
            "components_wall_s": dict(self.wall),
            "control_dt_s": self.control_dt,
            "phases": {name: {"steps": steps, "simulation_s": steps * self.control_dt}
                       for name, steps in self.phases.items()},
        }

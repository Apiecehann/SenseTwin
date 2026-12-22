"""Windows A05 worker. Run via port_timing so each build imports its tree."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import tracemalloc
from unittest.mock import patch

import numpy as np
import psutil


HERE = Path(__file__).resolve().parent
BASE = Path.cwd()
sys.path.insert(0, str(BASE))
PROCESS = psutil.Process()
WIDTH = 4800


def digest(values):
    return sha256(values.tobytes()).hexdigest()


def history():
    from tests.sensors.pbr_engine import graph_driven_trials as old
    from sensetwin.sensors.audio.pbr_engine.render import native_string

    data = old.drive(old.SOURCE)
    model, nuts = old.episode(data, True)
    batch = native_string._batch()
    assert native_string._supports_group(batch)
    return model, data["start"], nuts, data["tips"], batch


def current(data):
    from sensetwin.envs.sim2real_bench.aud05_drive import interpolate
    from sensetwin.envs.sim2real_bench.empirical_a05 import settled
    from sensetwin.sensors.audio.pbr_engine.render.native_numeric import _load

    model = settled(data["preload_n"].item(), sympathetic=True)
    path = data["tip_m"]
    nuts, tips = interpolate(path, data["angles_rad"], model)
    return model, path[0], nuts, tips, _load(os.environ["PBR_NATIVE_LIB"])


def prepare(policy):
    with np.load(HERE / "fixtures/seed42.npz") as data:
        args = history() if policy == "old" else current(data)
        model, start, nuts, tips, batch = args
        assert digest(nuts) == data["shared_sha256"]
        assert digest(tips) == data["tips_sha256"]
    import sensetwin

    assert Path(sensetwin.__file__).is_relative_to(BASE)
    assert len(tips) == len(nuts) == 1056000
    return model, start, np.ascontiguousarray(nuts), np.ascontiguousarray(
        tips), batch


def render(session, nuts, tips):
    output = []
    for i in range(0, len(tips), WIDTH):
        span = slice(i, i+WIDTH)
        block = session.render(i, nuts[span], tips[span])
        assert block.audit().balanced, i
        output.append(block.pressure_pa.ravel())
    return np.concatenate(output)


def configure(session, policy, diagnostic):
    if policy == "old":
        return session._live
    if policy == "B":
        return session.enable_response("B", diagnostics=diagnostic)
    return production(session, diagnostic)


def production(session, diagnostic):
    if diagnostic:
        return session.enable_response(diagnostics=True)
    return session


def measure(args, policy, diagnostic, count):
    model, start, nuts, tips, batch = args
    session = configure(model.recorder(start), policy, diagnostic)
    run = batch._run_jobs
    times = []
    renders = []

    def timed(*job):
        before = perf_counter()
        status = run(*job)
        times.append(perf_counter() - before)
        if policy == "old" or job[0][0].data.numeric.operation == 300:
            renders.append(status)
        return status

    with patch.object(batch, "_run_jobs", timed):
        before = perf_counter()
        pressure = render(session, nuts[:count], tips[:count])
        total = perf_counter() - before
    assert len(renders) == count // WIDTH
    assert len(pressure) == count
    peak = PROCESS.memory_info().peak_wset
    return dict(native_s=sum(times), total_s=total, calls=len(times),
                sha256=digest(pressure), peak_wset=peak)


def profile(args, policy, count, diagnostic, memory):
    if memory:
        tracemalloc.start()
    result = measure(args, policy, diagnostic, count)
    if memory:
        result["traced_peak_bytes"] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return result


def worker(policy):
    PROCESS.cpu_affinity([2])
    args = prepare(policy)
    print("ready", flush=True)
    for command in sys.stdin:
        count, diagnostic, memory, core = json.loads(command)
        PROCESS.cpu_affinity([core])
        result = profile(args, policy, count, diagnostic, memory)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    worker(sys.argv[1])

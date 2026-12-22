"""Paired Windows benchmark. Pass the frozen 2814d28a root as argument.

Run from repository root with the Release build in build/session.
Each worker runs one implementation from its own tree. Both timers cover
220 public session renders on the same aligned input. Native times sum
only the synchronous DLL calls. Wall times include slicing, energy audits
and pressure assembly, excluding model/session setup and input expansion.
"""

from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from subprocess import PIPE, Popen
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
SAMPLES = 1056000
ORDER = ["old", "A", "B", "A+", "B+"]


def launch(stack, root, build, policy):
    dll = root / build / "Release/pbr_principled.dll"
    env = dict(os.environ, PBR_NATIVE_LIB=str(dll))
    worker = HERE / "port_timing_worker.py"
    cmd = [sys.executable, "-B", str(worker), policy]
    process = stack.enter_context(Popen(
        cmd, cwd=root, env=env, stdin=PIPE, stdout=PIPE, text=True,
    ))
    stack.callback(process.stdin.close)
    return process, sha256(dll.read_bytes()).hexdigest()


def wait_ready(process):
    for line in process.stdout:
        if line.strip() == "ready":
            return
    raise RuntimeError("worker failed to start")


def submit(process, diag=False, memory=False, core=2):
    count = 4800 if memory else SAMPLES
    print(json.dumps([count, diag, memory, core]), file=process.stdin,
          flush=True)


def receive(process):
    return json.loads(process.stdout.readline())


def cycle(workers, order):
    results = {}
    for key in order:
        process = workers[key.rstrip("+")]
        submit(process, key.endswith("+"))
        results[key] = receive(process)
        print(key, results[key]["total_s"], flush=True)
    return results


def concurrent(first, second, expected):
    submit(second, core=4)
    assert receive(second)["sha256"] == expected
    before = perf_counter()
    submit(first)
    submit(second, core=4)
    pair = [receive(first), receive(second)]
    duration = perf_counter() - before
    assert all(row["sha256"] == expected for row in pair)
    return dict(pair=pair, wall_s=duration, samples_s=2*SAMPLES/duration)


def statistics(values):
    center = median(values)
    return dict(median=center, mad=median(abs(v-center) for v in values))


def summary(rounds, key):
    rows = [trial[key] for trial in rounds]
    result = {}
    for name in ("native_s", "total_s"):
        result[name] = statistics([row[name] for row in rows])
    result["samples_s"] = SAMPLES / result["total_s"]["median"]
    return result


def measure(workers, peer):
    warm = cycle(workers, ORDER)
    rounds = [cycle(workers, ORDER[::(-1)**i]) for i in range(5)]
    for key in ORDER:
        expected = warm[key.rstrip("+")]["sha256"]
        assert all(r[key]["sha256"] == expected for r in rounds)
    stats = {key: summary(rounds, key) for key in ORDER}
    extra = extras(workers, peer, warm)
    return dict(warmup=warm, rounds=rounds, summary=stats, extras=extra)


def extras(workers, peer, warm):
    result = {}
    for key in ("A", "B"):
        expected = warm[key]["sha256"]
        pair = concurrent(workers[key], peer[key], expected)
        submit(workers[key], memory=True)
        result[key] = dict(concurrent=pair, memory=receive(workers[key]))
    return result


def main(stack, frozen):
    root = Path.cwd()
    old, baseline = launch(stack, frozen, "port-2814a/build", "old")
    workers = dict(old=old)
    peer = {}
    for policy in ("A", "B"):
        workers[policy], candidate = launch(stack, root, "build/session",
                                            policy)
        peer[policy], _ = launch(stack, root, "build/session", policy)
    for proc in (*workers.values(), *peer.values()):
        wait_ready(proc)
    data = measure(workers, peer)
    data.update(old_dll=baseline, new_dll=candidate, core=2, peer_core=4,
                cpu=os.environ["PROCESSOR_IDENTIFIER"], python=sys.version,
                samples=SAMPLES, width=4800, diagnostic_suffix="+")
    output = HERE / "port_timing.json"
    output.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    with ExitStack() as stack:
        main(stack, Path(sys.argv[1]).resolve())

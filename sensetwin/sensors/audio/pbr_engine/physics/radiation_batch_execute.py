"""Mixed Warp/native execution for ragged radiation gain tasks."""
from __future__ import annotations


def run_auto(tasks):
    """Keep supported tasks on Warp and isolate non-subsonic root brackets."""
    # Sampled ZOH pose jumps can exceed the continuous-path speed bound.
    # Warp's Lipschitz bracket stays strict; native travel brackets own these.
    unsupported = [index for index, task in enumerate(tasks)
                   if task.geometry_kind == 2 and task.ratio >= 1.0]
    if not unsupported:
        return _run_window(tasks)
    selected = set(unsupported)
    supported = [task for index, task in enumerate(tasks)
                 if index not in selected]
    if supported:
        values, device = _run_window(supported)
    else:
        values = []
        device = dict(launch_count=0, h2d_count=0, d2h_count=0)
    result = []
    cursor = 0
    native_count = 0
    for index in range(len(tasks)):
        if index in selected:
            value, native = _native_reference(tasks[index])
            native_count += int(native)
            result.append(value)
        else:
            result.append(values[cursor])
            cursor += 1
    device["native_tasks"] = native_count
    return result, device


def _native_reference(task):
    from .radiation_batch import _reference
    from .radiation_batch_native import native_distance

    try:
        distance = native_distance(task)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise _failure([task], "native", error) from error
    if distance is None:
        raise _failure([task], "native", "native executor unavailable")
    return _reference(task, distance), True


def _run_window(tasks):
    from .radiation_warp_batch import _run_window

    try:
        return _run_window(tasks)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise _failure(tasks, "warp", error) from error


def _failure(tasks, backend, error):
    device = " device=cuda" if backend == "warp" else " device=cpu"
    budget = (f" budget={error!s};" if "budget exceeded" in str(error) else "")
    details = []
    for task in tasks:
        times = task.times
        window = ([float(times[0]), float(times[-1])]
                  if times is not None and len(times) else [])
        details.append(f"{task.name or 'unknown'} window={window}")
    return RuntimeError(
        f"radiation batch backend={backend}{device}{budget} failed; "
        f"reason={error!r}; tasks=[{'; '.join(details)}]; "
        f"original_error={error!r}")

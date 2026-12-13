"""FP64 CUDA Hunt-Crossley integration and causal FIR decimation."""
from __future__ import annotations

import warp as wp

@wp.struct
class ContactPlan:
    tau: wp.float64
    rate: wp.float64
    substeps: wp.int32
    oversample: wp.int32
    phase: wp.int32

@wp.struct
class IntegratedFrame:
    penetration: wp.float64
    velocity: wp.float64
    released: bool
    mean: wp.float64

@wp.struct
class IntegratedTrace:
    size: wp.int32
    released: bool

@wp.struct
class Decimation:
    force: wp.float64
    derivative: wp.float64


@wp.func
def _finite_row(event: wp.array(dtype=wp.float64, ndim=2),
                index: wp.int32) -> bool:
    finite = True
    for column in range(6):
        if not wp.isfinite(event[index, column]):
            finite = False
    return finite


@wp.func
def _physical_row(event: wp.array(dtype=wp.float64, ndim=2),
                  index: wp.int32) -> bool:
    positive = (event[index, 1] > 0.0 and event[index, 2] > 0.0
                and event[index, 3] > 0.0)
    return positive and event[index, 0] >= 0.0 and event[index, 4] >= 0.0


@wp.func
def _initial_phase(time_s: wp.float64, sample_rate: wp.float64,
                   oversample: wp.int32) -> wp.int32:
    position = time_s * sample_rate
    if not wp.isfinite(position):
        return -1
    fraction = position - wp.floor(position)
    phase = wp.int32(wp.floor(
        fraction * wp.float64(oversample) + wp.float64(0.5)))
    return wp.min(oversample, wp.max(0, phase))


@wp.func
def _contact_plan(event: wp.array(dtype=wp.float64, ndim=2),
                  index: wp.int32, sample_rate: wp.float64) -> ContactPlan:
    plan = ContactPlan()
    velocity = event[index, 1]
    mass = event[index, 2]
    stiffness = event[index, 3]
    damping = wp.float64(0.5625) * stiffness * stiffness * velocity
    plan.tau = wp.float64(2.87) * wp.pow(
        (mass * mass) / damping, wp.float64(0.2))
    if plan.tau < wp.float64(8.0e-5):
        plan.oversample = 16
    else:
        plan.oversample = 8
    plan.rate = wp.float64(plan.oversample) * sample_rate
    needed = wp.ceil(wp.float64(160.0) / (plan.rate * plan.tau))
    if not wp.isfinite(needed) or needed > wp.float64(4096.0):
        plan.substeps = 0
    else:
        plan.substeps = wp.max(1, wp.int32(needed))
    plan.phase = _initial_phase(event[index, 0], sample_rate,
                                plan.oversample)
    return plan


@wp.func
def _plan_is_valid(plan: ContactPlan) -> bool:
    return (wp.isfinite(plan.tau) and plan.tau > 0.0
            and wp.isfinite(plan.rate) and plan.rate > 0.0
            and plan.substeps > 0 and plan.phase >= 0)


@wp.func
def _prepare_event(
    rows: wp.array(dtype=wp.float64, ndim=2),
    trace: wp.array(dtype=wp.float64, ndim=2),
    counts: wp.array(dtype=wp.int32, ndim=1),
    valid: wp.array(dtype=wp.bool, ndim=1),
    event: wp.int32, sample_rate: wp.float64,
) -> ContactPlan:
    plan = _contact_plan(rows, event, sample_rate)
    valid[event] = False
    counts[event] = 0
    row_valid = _finite_row(rows, event) and _physical_row(rows, event)
    if not row_valid or not _plan_is_valid(plan):
        plan.substeps = 0
    if trace.shape[1] == 0:
        plan.substeps = 0
    return plan


@wp.func
def _integrate_frame(penetration: wp.float64, velocity: wp.float64,
                     mass: wp.float64, stiffness: wp.float64,
                     dissipation: wp.float64, dt: wp.float64,
                     substeps: wp.int32) -> IntegratedFrame:
    result = IntegratedFrame()
    total = wp.float64(0.0)
    for _ in range(substeps):
        penetration += dt * velocity
        if penetration <= 0.0:
            result.released = True
            break
        force = stiffness * penetration * wp.sqrt(penetration)
        force *= wp.max(wp.float64(0.0),
                        wp.float64(1.0) + dissipation * velocity)
        velocity -= dt * force / mass
        total += force
    result.penetration = penetration
    result.velocity = velocity
    result.mean = total / wp.float64(substeps)
    return result


@wp.func
def _zero_phase(trace: wp.array(dtype=wp.float64, ndim=2),
                event: wp.int32, phase: wp.int32):
    for index in range(phase):
        trace[event, index] = wp.float64(0.0)


@wp.func
def _advance_trace(rows: wp.array(dtype=wp.float64, ndim=2),
                   trace: wp.array(dtype=wp.float64, ndim=2),
                   event: wp.int32, plan: ContactPlan) -> IntegratedTrace:
    result = IntegratedTrace()
    result.size = plan.phase
    dt = wp.float64(1.0) / (plan.rate * wp.float64(plan.substeps))
    penetration = wp.float64(0.0)
    velocity = rows[event, 1]
    while not result.released and result.size < trace.shape[1]:
        integrated = _integrate_frame(
            penetration, velocity, rows[event, 2], rows[event, 3],
            rows[event, 4], dt, plan.substeps)
        if not wp.isfinite(integrated.mean):
            result.size = -1
            return result
        penetration = integrated.penetration
        velocity = integrated.velocity
        trace[event, result.size] = integrated.mean
        result.size += 1
        result.released = integrated.released
    return result


@wp.func
def _complete_size(result: IntegratedTrace) -> wp.int32:
    if result.released:
        return result.size
    return -1


@wp.func
def _write_slope(trace: wp.array(dtype=wp.float64, ndim=2),
                 slope: wp.array(dtype=wp.float64, ndim=2),
                 event: wp.int32, trace_size: wp.int32, rate: wp.float64):
    previous = wp.float64(0.0)
    for index in range(trace_size + 1):
        now = wp.float64(0.0)
        if index < trace_size:
            now = trace[event, index]
        slope[event, index] = (now - previous) * rate
        previous = now


@wp.func
def _publish_event(
    trace_size: wp.int32, plan: ContactPlan, capacity: wp.int32,
    metadata: wp.array(dtype=wp.int32, ndim=2),
    counts: wp.array(dtype=wp.int32, ndim=1),
    valid: wp.array(dtype=wp.bool, ndim=1), event: wp.int32,
) -> bool:
    fir_length = 96 * plan.oversample + 1
    frames = (trace_size + fir_length - 1 + plan.oversample - 1)
    frames = frames // plan.oversample
    if frames < 1:
        return False
    if frames > capacity:
        return False
    metadata[event, 0] = plan.oversample
    metadata[event, 1] = trace_size
    valid[event] = True
    counts[event] = wp.int32(frames)
    return True


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def integrate_events(
    rows: wp.array(dtype=wp.float64, ndim=2),
    trace: wp.array(dtype=wp.float64, ndim=2),
    slope: wp.array(dtype=wp.float64, ndim=2),
    metadata: wp.array(dtype=wp.int32, ndim=2),
    counts: wp.array(dtype=wp.int32, ndim=1),
    valid: wp.array(dtype=wp.bool, ndim=1),
    sample_rate: wp.float64,
    capacity: wp.int32,
):
    event = wp.tid()
    plan = _prepare_event(rows, trace, counts, valid, event, sample_rate)
    if plan.substeps <= 0:
        return
    _zero_phase(trace, event, plan.phase)
    trace_size = _complete_size(_advance_trace(rows, trace, event, plan))
    if trace_size < 0:
        return
    _write_slope(trace, slope, event, trace_size, plan.rate)
    _publish_event(trace_size, plan, capacity, metadata, counts, valid, event)


@wp.func
def _tap(fir8: wp.array(dtype=wp.float64, ndim=1),
         fir16: wp.array(dtype=wp.float64, ndim=1), index: wp.int32,
         oversample: wp.int32) -> wp.float64:
    if oversample == 16:
        return fir16[index]
    return fir8[index]


@wp.func
def _add_tap(
    trace: wp.array(dtype=wp.float64, ndim=2),
    slope: wp.array(dtype=wp.float64, ndim=2), event: wp.int32,
    index: wp.int32, tap: wp.float64, trace_size: wp.int32,
) -> Decimation:
    result = Decimation()
    if index < trace_size:
        result.force = tap * trace[event, index]
    result.derivative = tap * slope[event, index]
    return result


@wp.func
def _decimate_frame(
    trace: wp.array(dtype=wp.float64, ndim=2),
    slope: wp.array(dtype=wp.float64, ndim=2),
    fir8: wp.array(dtype=wp.float64, ndim=1),
    fir16: wp.array(dtype=wp.float64, ndim=1), event: wp.int32,
    frame: wp.int32, oversample: wp.int32, trace_size: wp.int32,
) -> Decimation:
    result = Decimation()
    fir_length = 96 * oversample + 1
    end = wp.int64(frame) * wp.int64(oversample)
    span = wp.int64(fir_length)
    first = wp.int32(wp.max(wp.int64(0), end - span + wp.int64(1)))
    last = wp.int32(wp.min(end, wp.int64(trace_size)))
    for index in range(first, last + 1):
        tap = _tap(fir8, fir16, wp.int32(end - wp.int64(index)), oversample)
        term = _add_tap(trace, slope, event, index, tap, trace_size)
        result.force += term.force
        result.derivative += term.derivative
    return result


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def decimate_events(
    trace: wp.array(dtype=wp.float64, ndim=2),
    metadata: wp.array(dtype=wp.int32, ndim=2),
    slope: wp.array(dtype=wp.float64, ndim=2),
    force: wp.array(dtype=wp.float64, ndim=2),
    derivative: wp.array(dtype=wp.float64, ndim=2),
    counts: wp.array(dtype=wp.int32, ndim=1),
    valid: wp.array(dtype=wp.bool, ndim=1),
    fir8: wp.array(dtype=wp.float64, ndim=1),
    fir16: wp.array(dtype=wp.float64, ndim=1),
):
    event = wp.tid()
    if not valid[event]:
        return
    oversample = metadata[event, 0]
    trace_size = metadata[event, 1]
    for frame in range(counts[event]):
        result = _decimate_frame(trace, slope, fir8, fir16, event, frame,
                                 oversample, trace_size)
        force[event, frame] += result.force
        derivative[event, frame] += result.derivative

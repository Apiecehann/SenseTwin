"""Synchronous ctypes binding for the unified native PBR job ABI."""
import ctypes as C
from enum import IntEnum
from threading import RLock
import numpy as np
from .native_descriptors import (
    DoublePtr, Int32Ptr, PbrPortWorkJob, PbrMovingDistanceJob,
    PbrSharedWorkJob, PbrPortIntervalJob, PbrLinearIntervalJob,
)
from .native_string_job import PbrStringJob
from .native_reconstruction import PbrReconstructionJob
PBR_FIXED_PARALLELISM, PBR_SUMMARY_SIZE = 8, 10
PBR_EVENT_ROW_SIZE, PBR_MODE_ROW_SIZE = 6, 4
PBR_JOB_ABI_VERSION = 2
class PbrJobKind(IntEnum):
    PREPARE_IMPACT_PULSES = 0
    IMPACT, PULSE_BANK, CONTINUOUS_BANK = 1, 2, 3
    FORCED_AUDIO, MODAL_ENERGY, FORCED_ENERGY = 4, 5, 6
    FORCED_SUMMARY, FORCED_CHECKPOINTS, SDT_FLUID = 7, 8, 9
    SDT_LUGRE, FORCED_SPARSE_SUMMARY = 10, 11
    MOVING_DISTANCE, SHARED_WORK, STRING = 12, 13, 14
    PORT_WORK, PORT_INTERVAL, RECONSTRUCTION = 15, 16, 17
    LINEAR_INTERVAL, KIND_COUNT = 18, 19
class PbrStatus(IntEnum):
    SUCCESS = 0
    INVALID = -1
    OPERATION = -2
    PULSE = -3
    NONFINITE = -4
    EXCEPTION = -99
_MODE_FIELDS = [("modes", DoublePtr), ("n_modes", C.c_int32),
                ("quad", DoublePtr)]
_STATE_FIELDS = [("initial_q", DoublePtr), ("initial_v", DoublePtr)]
_LISTENER_FIELDS = [("listener_real", DoublePtr),
                    ("listener_imag", DoublePtr),
                    ("listener_stride", C.c_int32)]
_ENERGY_OUTPUTS = [
    ("out_energy", DoublePtr), ("out_input_work", DoublePtr),
    ("out_radiated_energy", DoublePtr), ("out_nonradiative_loss", DoublePtr),
    ("out_balance_residual", DoublePtr)]

class PbrPreparePulsesJob(C.Structure):
    _fields_ = [("events", DoublePtr), ("n_events", C.c_int32),
                ("out_pulses", DoublePtr), ("out_derivatives", DoublePtr),
                ("pulse_stride", C.c_int32), ("n_samples", C.c_int32)]

class PbrImpactJob(C.Structure):
    _fields_ = [
        ("modes_a", DoublePtr), ("n_modes_a", C.c_int32),
        ("quad_a", DoublePtr), ("pickup_a", DoublePtr),
        ("modes_b", DoublePtr), ("n_modes_b", C.c_int32),
        ("quad_b", DoublePtr), ("pickup_b", DoublePtr),
        ("listener_real_a", DoublePtr), ("listener_imag_a", DoublePtr),
        ("listener_real_b", DoublePtr), ("listener_imag_b", DoublePtr),
        ("listener_stride", C.c_int32), ("listener_readout", C.c_int32),
        ("events", DoublePtr), ("n_events", C.c_int32),
        ("seating_decay", DoublePtr), ("out_audio", DoublePtr),
        ("out_force", DoublePtr), ("out_dforce_dt", DoublePtr),
        ("out_event_force", DoublePtr), ("out_event_dforce_dt", DoublePtr),
        ("pulse_stride", C.c_int32), ("n_samples", C.c_int32),
    ]

class PbrPulseBankJob(C.Structure):
    _fields_ = _MODE_FIELDS + _LISTENER_FIELDS + [
        ("pickup", DoublePtr), ("events", DoublePtr), ("n_events", C.c_int32),
        ("seating_decay", DoublePtr), ("pulses", DoublePtr),
        ("pulse_stride", C.c_int32), ("out_audio", DoublePtr),
        ("n_samples", C.c_int32),
    ]

class PbrContinuousBankJob(C.Structure):
    _fields_ = _MODE_FIELDS + _LISTENER_FIELDS + [
        ("drive_tracks", DoublePtr), ("out_audio", DoublePtr),
        ("n_samples", C.c_int32),
    ]

class PbrForcedAudioJob(C.Structure):
    _fields_ = _MODE_FIELDS + _STATE_FIELDS + _LISTENER_FIELDS + [
        ("forcing_tracks", DoublePtr), ("out_audio", DoublePtr),
        ("final_q", DoublePtr), ("final_v", DoublePtr),
        ("n_samples", C.c_int32),
    ]

class PbrModalEnergyJob(C.Structure):
    _fields_ = _MODE_FIELDS + [
        ("radiation_resistance", DoublePtr), ("drive_tracks", DoublePtr),
    ] + _ENERGY_OUTPUTS + [("n_samples", C.c_int32)]

class PbrForcedEnergyJob(C.Structure):
    _fields_ = _MODE_FIELDS + _STATE_FIELDS + [
        ("radiation_resistance", DoublePtr), ("forcing_tracks", DoublePtr),
    ] + _ENERGY_OUTPUTS + [("n_samples", C.c_int32)]

class PbrForcedSummaryJob(C.Structure):
    _fields_ = _MODE_FIELDS + _STATE_FIELDS + [
        ("radiation_resistance", DoublePtr), ("forcing_tracks", DoublePtr),
        ("allowance_tracks", DoublePtr), ("out_summary", DoublePtr),
        ("n_samples", C.c_int32)]

class PbrForcedCheckpointsJob(C.Structure):
    _fields_ = _MODE_FIELDS + _STATE_FIELDS + [
        ("radiation_resistance", DoublePtr), ("forcing_tracks", DoublePtr),
        ("allowance_tracks", DoublePtr), ("out_summary", DoublePtr),
        ("n_samples", C.c_int32), ("checkpoints", Int32Ptr),
        ("n_checkpoints", C.c_int32), ("out_checkpoint_work", DoublePtr)]

class PbrForcedSparseSummaryJob(C.Structure):
    _fields_ = _MODE_FIELDS + _STATE_FIELDS + [
        ("radiation_resistance", DoublePtr), ("forcing_tracks", DoublePtr),
        ("allowance_tracks", DoublePtr), ("interval_offsets", Int32Ptr),
        ("interval_lengths", Int32Ptr), ("out_summary", DoublePtr),
        ("n_intervals", C.c_int32), ("n_drive_samples", C.c_int32),
        ("tail_samples", C.c_int32)]

class PbrFluidJob(C.Structure):
    _fields_ = [
        ("power_w", DoublePtr), ("aux_power_w", DoublePtr),
        ("flow_mod", DoublePtr), ("bubble_rate_hz", DoublePtr),
        ("fill_fraction", DoublePtr), ("min_radius_m", C.c_double),
        ("max_radius_m", C.c_double), ("exp_radius", C.c_double),
        ("rise_factor", C.c_double), ("viscosity_cst", C.c_double),
        ("shear_gain", C.c_double), ("bubble_gain", C.c_double),
        ("cup_height_m", C.c_double), ("cup_radius_m", C.c_double),
        ("cup_q", C.c_double), ("cup_mix", C.c_double),
        ("drop_times_s", DoublePtr), ("drop_radii_m", DoublePtr),
        ("drop_amps", DoublePtr), ("n_drops", C.c_int32),
        ("seed", C.c_uint64), ("out_audio", DoublePtr),
        ("n_samples", C.c_int32)]

class PbrLugreJob(C.Structure):
    _fields_ = [
        ("frequency_hz", DoublePtr), ("rt60_s", DoublePtr),
        ("modal_mass_kg", DoublePtr), ("gains", DoublePtr),
        ("n_modes", C.c_int32), ("k_static", C.c_double),
        ("k_dynamic", C.c_double), ("stribeck_vel", C.c_double),
        ("break_away", C.c_double), ("bristle_stiffness", C.c_double),
        ("bristle_dissipation", C.c_double), ("viscosity", C.c_double),
        ("noisiness", C.c_double), ("seed", C.c_uint64),
        ("slip_vel_m_s", DoublePtr), ("normal_force_n", DoublePtr),
        ("out_audio", DoublePtr), ("n_samples", C.c_int32)]

class PbrJobData(C.Union):
    _fields_ = list(zip(
        ("prepare_pulses", "impact", "pulse_bank", "continuous_bank",
         "forced_audio", "modal_energy", "forced_energy", "forced_summary",
         "forced_checkpoints", "forced_sparse_summary", "fluid", "lugre",
         "moving_distance", "shared_work", "string", "port_work",
         "port_interval", "reconstruction", "linear_interval"),
        (PbrPreparePulsesJob, PbrImpactJob, PbrPulseBankJob,
         PbrContinuousBankJob, PbrForcedAudioJob, PbrModalEnergyJob,
         PbrForcedEnergyJob, PbrForcedSummaryJob, PbrForcedCheckpointsJob,
         PbrForcedSparseSummaryJob, PbrFluidJob, PbrLugreJob,
         PbrMovingDistanceJob, PbrSharedWorkJob, PbrStringJob,
         PbrPortWorkJob, PbrPortIntervalJob, PbrReconstructionJob,
         PbrLinearIntervalJob),
    ))

class PbrJob(C.Structure):
    _fields_ = [("kind", C.c_int32), ("sample_rate", C.c_double),
                ("data", PbrJobData)]

class PbrBatchOptions(C.Structure):
    _fields_ = [("parallelism", C.c_int32),
                ("abi_version", C.c_int32)]

_PAYLOAD_NAMES = dict(zip(PbrJobKind, (
    "prepare_pulses impact pulse_bank continuous_bank forced_audio "
    "modal_energy forced_energy forced_summary forced_checkpoints "
    "fluid lugre forced_sparse_summary moving_distance shared_work "
    "string port_work port_interval reconstruction linear_interval").split()))

def _assert_fixed_parallelism() -> None:
    assert PBR_FIXED_PARALLELISM == 8, "PBR ABI requires fixed P=8"

def _array_pointer(array, target):
    dtype = np.int32 if isinstance(target, Int32Ptr) else np.float64
    values = np.ascontiguousarray(array, dtype=dtype)
    if values.ndim == 0:
        raise ValueError("Native ABI arrays must have at least one dimension")
    pointer = {np.int32: Int32Ptr, np.float64: DoublePtr}[dtype]
    return values.ctypes.data_as(pointer), values

def _field_value(value, target):
    if not isinstance(value, np.ndarray):
        return value, ()
    pointer, owner = _array_pointer(value, target)
    return pointer, (owner,)

def _assign_fields(payload, fields):
    owners = []
    for name, value in fields.items():
        if not hasattr(payload, name):
            kind = type(payload).__name__
            raise ValueError(f"Unknown {kind} field: {name}")
        converted, kept = _field_value(value, getattr(payload, name))
        setattr(payload, name, converted)
        owners.extend(kept)
    return owners

def _fill_data(data, payload, fields):
    if payload is None:
        return _assign_fields(data, fields)
    if type(payload) is not type(data):
        raise ValueError(f"{type(data).__name__} payload required")
    C.memmove(C.byref(data), C.byref(payload), C.sizeof(data))
    return []

def make_job(kind, *, sample_rate=48000.0, payload=None, **fields):
    """Build one descriptor; NumPy fields become owning ctypes pointers.
    Raw payload copies require run(..., owners=...) for external buffers.
    """
    kind = PbrJobKind(kind)
    if kind is PbrJobKind.KIND_COUNT:
        raise ValueError("PBR_JOB_KIND_COUNT is not a job kind")
    job = PbrJob()
    job.kind = int(kind)
    job.sample_rate = float(sample_rate)
    data = getattr(job.data, _PAYLOAD_NAMES[kind])
    job._owners = _fill_data(data, payload, fields)
    return job

def _pointers(value):
    if isinstance(value, (C.Structure, C.Union)):
        for field, _ in value._fields_:
            yield from _pointers(getattr(value, field))
    else:
        yield value

def _descriptor_owners(jobs):
    owners = [owner for job in jobs for owner in getattr(job, "_owners", ())]
    return owners + [
        owner for job in jobs for pointer in _pointers(job.data)
        for owner in (getattr(pointer, "_objects", None) or {}).values()]

def raise_for_status(code, *, index=None) -> None:
    """Map native diagnostics to the existing Python error vocabulary."""
    if code == 0:
        return
    scope = {None: "batch"}.get(index, f"job {index}")
    if code == PbrStatus.INVALID:
        raise ValueError(f"Native PBR {scope} rejected input (status {code})")
    raise RuntimeError(f"Native PBR {scope} failed with code {code}")

def _validate_jobs(jobs) -> None:
    if any(not isinstance(job, PbrJob) for job in jobs):
        raise TypeError("NativeBatch requires PbrJob descriptors")
    if len(jobs) > np.iinfo(np.int32).max:
        raise ValueError("Too many native PBR jobs")

class NativeBatch:
    """Own the binding; descriptors and buffers remain call-local."""
    def __init__(self, sdt_so) -> None:
        _assert_fixed_parallelism()
        self.sdt_so = sdt_so
        self._run_jobs = sdt_so.sdt_pbr_run_jobs
        self._run_jobs.argtypes = [C.POINTER(PbrJob), C.c_int,
                                   C.POINTER(PbrBatchOptions), Int32Ptr]
        self._run_jobs.restype = C.c_int
        self.parallelism = PBR_FIXED_PARALLELISM
        self._lock = RLock()

    def moving_distance(self, pose_track, points, receivers, times, current,
                        ratios, travel, *, sample_rate,
                        minimum_distance=0.0):
        """Render one moving geometry call through the native TBB job."""
        request = (pose_track, points, receivers, times, current, ratios,
                   travel)
        return self.moving_distances(
            [request], sample_rate=sample_rate,
            minimum_distance=minimum_distance)[0]

    def moving_distances(self, requests, *, sample_rate,
                         minimum_distance=0.0):
        """Render moving geometry requests in one transactional native run."""
        from .native_moving_distance import moving_distances

        return moving_distances(
            self, requests, sample_rate=sample_rate,
            minimum_distance=minimum_distance)

    def run(self, jobs, *, owners=()):
        """Submit synchronously and return a copied status array."""
        items = list(jobs)
        _validate_jobs(items)
        descriptors = (PbrJob * len(items))(*items)
        statuses = np.zeros(len(items), dtype=np.int32)
        options = PbrBatchOptions(self.parallelism, PBR_JOB_ABI_VERSION)
        keepalive = list(owners) + _descriptor_owners(items)
        with self._lock:
            code = self._run_jobs(
                descriptors, len(items), C.byref(options),
                statuses.ctypes.data_as(Int32Ptr))
        result = statuses.copy()
        raise_for_status(code)
        for index, status in enumerate(result):
            raise_for_status(int(status), index=index)
        return result

_assert_fixed_parallelism()

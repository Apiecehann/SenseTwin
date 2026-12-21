"""ctypes payloads for moving distance and shared work jobs."""
import ctypes as C

DoublePtr = C.POINTER(C.c_double)
Int32Ptr = C.POINTER(C.c_int32)


class PbrMovingDistanceJob(C.Structure):
    _fields_ = [
        ("pose_track", DoublePtr), ("n_poses", C.c_int32),
        ("points", DoublePtr), ("n_nodes", C.c_int32),
        ("receivers", DoublePtr), ("n_samples", C.c_int32),
        ("times", DoublePtr), ("current", DoublePtr),
        ("ratios", DoublePtr), ("travel", DoublePtr),
        ("minimum_distance", C.c_double),
        ("out_distances", DoublePtr), ("out_flags", Int32Ptr),
    ]


class PbrSharedWorkJob(C.Structure):
    _fields_ = [
        ("modes", DoublePtr), ("radiation", DoublePtr),
        ("initial", DoublePtr), ("forces", DoublePtr),
        ("prefixes", DoublePtr), ("terminal", DoublePtr),
        ("n_modes", C.c_int32), ("n_samples", C.c_int32),
        ("n_sources", C.c_int32),
    ]


class PbrPortWorkJob(C.Structure):
    _fields_ = [
        ("modes", DoublePtr),
        ("radiation", DoublePtr),
        ("initial", DoublePtr),
        ("forces", DoublePtr),
        ("prefixes", DoublePtr),
        ("terminal", DoublePtr),
        ("motion", DoublePtr),
        ("sizes", Int32Ptr),
        ("n_modes", C.c_int32),
        ("n_samples", C.c_int32),
        ("n_banks", C.c_int32),
        ("n_sources", C.c_int32),
    ]


class PbrPortIntervalJob(C.Structure):
    _fields_ = [
        ("modes", DoublePtr), ("radiation", DoublePtr),
        ("initial", DoublePtr), ("forces", DoublePtr),
        ("prefixes", DoublePtr), ("terminal", DoublePtr),
        ("motion", DoublePtr), ("lengths", Int32Ptr),
        ("n_modes", C.c_int32), ("n_samples", C.c_int32),
        ("n_steps", C.c_int32), ("n_sources", C.c_int32),
    ]


class PbrLinearIntervalJob(C.Structure):
    _fields_ = [
        ("modes", DoublePtr), ("radiation", DoublePtr),
        ("initial", DoublePtr), ("forces", DoublePtr),
        ("lengths", Int32Ptr), ("sizes", Int32Ptr),
        ("links", DoublePtr), ("opening", DoublePtr),
        ("prefixes", DoublePtr), ("terminal", DoublePtr),
        ("motion", DoublePtr), ("traces", DoublePtr),
        ("n_modes", C.c_int32), ("n_samples", C.c_int32),
        ("n_steps", C.c_int32), ("n_sources", C.c_int32),
        ("n_banks", C.c_int32), ("n_links", C.c_int32),
    ]

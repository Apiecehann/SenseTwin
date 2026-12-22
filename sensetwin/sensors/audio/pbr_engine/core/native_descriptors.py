"""ctypes payloads for motion, work and SDT jobs."""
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


class PbrNonlinearIntervalJob(C.Structure):
    _fields_ = [
        ("modes", DoublePtr), ("radiation", DoublePtr),
        ("initial", DoublePtr), ("forces", DoublePtr),
        ("sizes", Int32Ptr), ("pickups", DoublePtr),
        ("controls", DoublePtr), ("opening", DoublePtr),
        ("prefixes", DoublePtr), ("terminal", DoublePtr),
        ("motion", DoublePtr), ("traces", DoublePtr),
        ("n_modes", C.c_int32), ("n_samples", C.c_int32),
        ("n_banks", C.c_int32), ("n_links", C.c_int32),
        ("max_depth", C.c_int32), ("tolerance", C.c_double),
    ]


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

"""Native job for point-wise reconstruction of measured intervals."""
import ctypes as C

from .native_descriptors import DoublePtr, Int32Ptr


class PbrReconstructionJob(C.Structure):
    _fields_ = [
        ("rows", DoublePtr), ("offsets", Int32Ptr), ("seeds", Int32Ptr),
        ("weights", DoublePtr), ("n_rows", C.c_int32),
        ("n_samples", C.c_int32),
    ]

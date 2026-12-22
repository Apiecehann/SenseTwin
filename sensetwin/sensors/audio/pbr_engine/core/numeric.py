"""Submit numerical work without loading descriptors at import time."""


def numeric(operation, params, inputs, n_output, *, batch=None):
    """Return a flat FP64 result, or raise with the failing input index."""
    from .native_numeric import submit
    return submit(operation, params, inputs, n_output, batch)

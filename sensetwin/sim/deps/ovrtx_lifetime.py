"""Explicit native RTX teardown (docs/01-dependencies §11)."""


def destroy_renderer(renderer):
    """Release native resources while the caller still holds its device guard.

    Newer OVRTX exposes destroy(). The installed older wheel puts the same
    idempotent handle cleanup only in __del__; invoke it explicitly so retained
    output handles, traceback frames or cycles cannot delay native teardown.
    """
    destroy = getattr(renderer, "destroy", None)
    if destroy is not None:
        destroy()
    else:
        renderer.__del__()

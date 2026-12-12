"""Pure-SDT native job construction and execution."""
from __future__ import annotations

from ..core.constants import SR
from .native_batch import PbrJobKind, make_job


def _run(renderer, kind, fields, out):
    job = make_job(kind, sample_rate=SR, out_audio=out,
                   n_samples=len(out), **fields)
    try:
        renderer.native_batch.run([job])
    except (RuntimeError, ValueError) as error:
        raise RuntimeError(f"Native SDT {kind.name} failed: {error}") from error
    return out


def fluid(renderer, fields, out, drops):
    """Submit one fluid voice through the mandatory native batch ABI."""
    return _run(renderer, PbrJobKind.SDT_FLUID, fields, out)


def lugre(renderer, fields, out):
    """Submit one LuGre voice through the mandatory native batch ABI."""
    return _run(renderer, PbrJobKind.SDT_LUGRE, fields, out)

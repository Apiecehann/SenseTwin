"""Reuse one deterministic primary plan and modal response per observation."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace

from ..plan_cache import _freeze


@dataclass(frozen=True)
class _SlideWork:
    """Publish whole snapshots to isolate copied listener contexts."""
    plan_key: tuple | None = None
    plan: object = None
    response_key: tuple | None = None
    response: object = None


_work = ContextVar("slide_work", default=None)


@contextmanager
def slide_scope():
    token = _work.set(_SlideWork())
    try:
        yield
    finally:
        _work.reset(token)


def primary_plan(compile_plan, *args, **kwargs):
    work = _work.get()
    if work is None:
        return compile_plan(*args, **kwargs)
    # Geometry equality omits material overrides. Include all declared fields.
    key = (compile_plan, _freeze(args), _freeze(kwargs))
    if key != work.plan_key:
        plan = compile_plan(*args, **kwargs)
        _work.set(replace(work, plan=deepcopy(plan), plan_key=key))
        return plan
    return deepcopy(work.plan)


def modal_response(render, plan, excitation):
    work = _work.get()
    if work is None:
        return render(plan, excitation)
    bank = plan.receiver
    key = (render, plan.cutoff_hz, plan.baffle_radius_m,
           _freeze(bank.frequency_hz), _freeze(bank.rt60_s),
           _freeze(bank.radiation_magnitude), _freeze(excitation))
    if key != work.response_key:
        response = render(plan, excitation)
        response.setflags(write=False)
        _work.set(replace(work, response=response, response_key=key))
        return response
    return work.response

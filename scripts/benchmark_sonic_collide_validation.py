"""Streaming benchmark apply validation and resource-safe plan inspection."""
from __future__ import annotations

from contextlib import suppress


def compile_plan(renderer, applied, stages):
    from sensetwin.sensors.audio.pbr_engine.render.prepared import (
        prepare_source_plan,
    )
    import time
    started = time.perf_counter()
    try:
        plan = prepare_source_plan(renderer, applied)
    finally:
        stages["friction_source_compile_s"] = time.perf_counter() - started
    if plan is None:
        return {}
    try:
        metadata = plan.reference_metadata()
    finally:
        plan.close()
    compile_meta = metadata.get("compile")
    return {"compile": compile_meta} if compile_meta is not None else {}


def run_apply(contacts, root, observation, spool_type, record_type, operation):
    spools = []

    def factory(*args, **kwargs):
        spool = spool_type(*args, **kwargs)
        spools.append(spool)
        return spool

    try:
        return operation(
            contacts, root, observation_reader=observation,
            spool_factory=factory, record_factory=record_type)
    finally:
        for spool in spools:
            with suppress(Exception):
                spool.close()


def validate_apply(manifest):
    validate_clock(manifest)
    validate_window(manifest.window)


def validate_clock(manifest):
    if manifest.sample_rate <= 0.0 or manifest.n_samples <= 0:
        raise ValueError("streaming apply requires a positive audio clock")
    if manifest.channel_count != 2:
        raise ValueError("Sonic Collide benchmark requires stereo output")


def validate_window(window):
    if window.get("core_s", 0.0) <= 0.0:
        raise ValueError("streaming apply requires a positive core window")
    if min(window.get("pre_roll_s", 0.0), window.get("tail_s", 0.0)) < 0:
        raise ValueError("streaming window margins must be nonnegative")

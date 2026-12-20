"""Configure the measured contact stream and episode horizon."""

from __future__ import annotations

import argparse
from functools import wraps
from typing import Any


def _ensure_pbr_contacts(args: argparse.Namespace, cfg: Any) -> None:
    from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg

    if cfg.sensors.automatic_contacts is None:
        cfg.sensors.automatic_contacts = AutomaticContactCfg()
    contacts = cfg.sensors.automatic_contacts
    contacts.capture_substeps = True
    contacts.rigid_work = getattr(args, 'rigid_work', 'off')
    contacts.substep_force_capacity = int(
        getattr(args, "substep_force_capacity", 262144))
    if contacts.substep_force_capacity <= 0:
        raise ValueError("--substep-force-capacity must be positive")


def _configure_pbr_horizon(args: argparse.Namespace, cfg: Any) -> None:
    """Keep evidence updates while deferring reset to the wave boundary."""
    steps = int(getattr(args, "max_steps", 0) or 0)
    control_dt = float(cfg.sim.dt) * float(cfg.decimation)
    cfg.episode.length_s = max(
        float(cfg.episode.length_s), steps * control_dt + 1.0)
    success = cfg.terminations.success
    if success is None or success.func is None:
        return
    update_evidence = success.func

    @wraps(update_evidence)
    def update_without_termination(env, out, **params):
        update_evidence(env, out, **params)
        out.zero_()

    success.func = update_without_termination

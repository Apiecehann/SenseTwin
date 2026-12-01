"""Model policy registry mapping canonical names (`act`, `dp`, `dp3`, `ode`, `vla_wam`) to builders & configs."""
from __future__ import annotations

from typing import Any, Callable

from sensetwin.learning.policies.act import ACTConfig, ACTPolicy
from sensetwin.learning.policies.diffusion import DiffusionConfig, DiffusionPolicy
from sensetwin.learning.policies.dp3 import DP3Config, DP3Policy
from sensetwin.learning.policies.interfaces import ModelPolicy
from sensetwin.learning.policies.ode_policy import ODEConfig, ODEPolicy
from sensetwin.learning.policies.vla_wam import VLAWAMConfig, VLAWAMPolicy

__all__ = [
    "MODEL_BUILDERS",
    "MODEL_CONFIGS",
    "MODEL_POLICIES",
    "Policy",
    "build_model",
    "model_diagnostics",
    "model_name",
]

Policy = ACTPolicy | DiffusionPolicy | DP3Policy | ODEPolicy | VLAWAMPolicy

MODEL_POLICIES: tuple[str, ...] = ("act", "dp", "dp3", "ode", "vla_wam", "pi05")

MODEL_BUILDERS: dict[str, Callable[..., ModelPolicy]] = {
    "act": ACTPolicy,
    "dp": DiffusionPolicy,
    "dp3": DP3Policy,
    "ode": ODEPolicy,
    "vla_wam": VLAWAMPolicy,
}

MODEL_CONFIGS: dict[str, type[Any]] = {
    "act": ACTConfig,
    "dp": DiffusionConfig,
    "dp3": DP3Config,
    "ode": ODEConfig,
    "vla_wam": VLAWAMConfig,
}


def build_model(name: str, **kwargs: Any) -> ModelPolicy:
    builder = MODEL_BUILDERS.get(name)
    if builder is not None:
        return builder(**kwargs)
    if name in MODEL_POLICIES:
        raise NotImplementedError(
            f"{name!r} is a declared model policy and nothing builds it directly without an external VLM checkpoint; "
            f"use 'vla_wam' for multi-rate VLA/WAM or one of {sorted(MODEL_BUILDERS)}"
        )
    raise ValueError(f"unknown model policy {name!r}; expected one of {MODEL_POLICIES}")


def model_diagnostics(name: str) -> tuple[str, ...]:
    builder = MODEL_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"unknown model policy {name!r}; expected one of {sorted(MODEL_BUILDERS)}")
    return tuple(getattr(builder, "DIAGNOSTICS", ()))


def model_name(policy: Any) -> str:
    declared = getattr(policy, "MODEL_NAME", "")
    if not isinstance(declared, str) or not declared:
        raise ValueError(f"{type(policy).__name__} declares no MODEL_NAME")
    if declared not in MODEL_BUILDERS:
        raise ValueError(f"{type(policy).__name__} declares MODEL_NAME={declared!r}, not in {sorted(MODEL_BUILDERS)}")
    return declared

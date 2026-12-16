"""Settings for fixed-budget, all-demonstration Twin26 training."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field

from sensetwin.learning.twin26.official import MODES


def _default_device() -> str:
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True, slots=True)
class Twin26TrainConfig:
    """Self-contained Twin26 training configuration enforcing `>=224x224` and `(8, 4, 30)` contracts."""

    policy_id: str
    dataset_path: str
    out_dir: str
    train_seed: int = 0
    split_seed: int = 2026
    val_fraction: InitVar[float] = 0.0
    max_steps: int = 20000
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    log_every_steps: int = 1000
    device: str = field(default_factory=_default_device)
    num_workers: int = 0
    require_track_modalities: bool = True
    external_mode: str = "real"  # "real" | "prepare_only" | "smoke_surrogate"
    pretrained_lift3d_ckpt: str | None = None
    ema_decay: float = 0.995
    # Older callers used the validation interval as their logging cadence.
    val_every_steps: InitVar[int | None] = None

    experiment_mode: str = "official"
    expected_lock: str | None = None

    def __post_init__(self, val_fraction: float, val_every_steps: int | None) -> None:
        if self.experiment_mode not in MODES:
            raise ValueError(f"experiment_mode must be one of {MODES}")
        if self.experiment_mode == "official" and self.external_mode != "real":
            raise ValueError("Official experiments require real execution. Use --experiment-mode debug for smoke tests.")
        if val_fraction != 0:
            raise ValueError("Twin26 uses all demonstrations for training. Set val_fraction=0.")
        if val_every_steps is not None:
            object.__setattr__(self, "log_every_steps", val_every_steps)

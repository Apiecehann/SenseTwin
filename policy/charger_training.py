"""Training state for frozen ChargerSocket heads (docs/09-policy §18a)."""
import copy
import math
import random
import warnings

import numpy as np
import torch

from policy.umi_reference.ema_model import EMAModel


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_state():
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_random_state(state):
    random.setstate(state["python"])
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def monitoring_loss(method, components, config):
    if method == "ode":
        weight = config["heads"][method]["options"].get("gripper_loss_weight", 0.1)
        return components["joints"] + weight * components["gripper"]
    return (7 * components["joints"] + components["gripper"]) / 8


class TrainingState:
    """Own the optimizer, EMA and phase-local schedule; never infer missing state."""
    def __init__(self, model, config, total_steps, device, checkpoint=None, *, resume=False):
        if total_steps <= 0:
            raise ValueError("Training schedule requires a positive number of updates")
        self.model = model
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        backbone_lr = config.get("backbone_learning_rate")
        if backbone_lr is not None:
            dino_params, main_params = [], []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if "dino_top" in name:
                    dino_params.append(param)
                else:
                    main_params.append(param)
            if not dino_params:
                raise ValueError("backbone_learning_rate configured, but no trainable dino_top parameters found")
            param_groups = [
                {"params": main_params, "lr": float(config["learning_rate"]), "base_lr": float(config["learning_rate"])},
                {"params": dino_params, "lr": float(backbone_lr), "base_lr": float(backbone_lr)},
            ]
        else:
            param_groups = [{"params": self.parameters, "lr": float(config["learning_rate"]), "base_lr": float(config["learning_rate"])}]
        self.optimizer = torch.optim.AdamW(param_groups, lr=config["learning_rate"],
                                           betas=tuple(config.get('betas', (0.95, 0.999))),
                                           weight_decay=float(config.get('weight_decay', 1e-6)),
                                           fused=str(device).startswith("cuda"))
        warmup = int(config.get("warmup_updates", 2000))
        floor = float(config.get("min_lr_ratio", 0.01))
        if not 0 <= warmup < total_steps or not 0 <= floor <= 1:
            raise ValueError("Require 0 <= warmup_updates < schedule budget and 0 <= min_lr_ratio <= 1")

        def multiplier(step):
            if step < warmup:
                return (step + 1) / max(1, warmup)
            fraction = min(1., (step - warmup) / max(1, total_steps - warmup - 1))
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * fraction))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, multiplier)
        self.ema = EMAModel(copy.deepcopy(model), **config.get("ema", {"power": 0.75}))
        self.restored = dict(optimizer=False, ema=False, scheduler=False, random=False)
        if checkpoint is None:
            return
        if resume:
            required = ("raw_model", "optimizer", "ema", "scheduler", "random_state", "training")
            missing = [key for key in required if key not in checkpoint]
            if missing:
                raise ValueError(f"Exact resume requires full training state; missing {missing}. Use --continue-from.")
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.restored["optimizer"] = True
        if "ema" in checkpoint:
            self.ema.averaged_model.load_state_dict(checkpoint["model"])
            # Custom normalizers recreate parameters on the checkpoint's CPU device.
            self.ema.averaged_model.to(device).requires_grad_(False)
            self.ema.optimization_step = checkpoint["ema"]["optimization_step"]
            self.ema.decay = checkpoint["ema"]["decay"]
            self.restored["ema"] = True
        if resume:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            restore_random_state(checkpoint["random_state"])
            self.restored.update(scheduler=True, random=True)
        else:
            # A new phase has a fresh schedule even when Adam moments are available.
            for idx, group in enumerate(self.optimizer.param_groups):
                base_lr = float(config["backbone_learning_rate"]) if (idx == 1 and config.get("backbone_learning_rate") is not None) else float(config["learning_rate"])
                group["initial_lr"] = base_lr
                group["lr"] = base_lr * multiplier(0)
            if not self.restored["optimizer"] or not self.restored["ema"]:
                warnings.warn("Legacy checkpoint lacks optimizer and/or EMA state: this is a warm start, not exact resume.")

    def step(self, loss, gradient_clip):
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters, gradient_clip, error_if_nonfinite=True)
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.ema.step(self.model)
        # The shared EMA updates parameters; non-parameter running statistics copy exactly.
        with torch.no_grad():
            for source, target in zip(self.model.buffers(), self.ema.averaged_model.buffers()):
                target.copy_(source)
        self.scheduler.step()
        return lr

    def checkpoint(self):
        return dict(raw_model=self.model.state_dict(), model=self.ema.averaged_model.state_dict(),
                    optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                    ema=dict(optimization_step=self.ema.optimization_step, decay=self.ema.decay),
                    random_state=random_state())

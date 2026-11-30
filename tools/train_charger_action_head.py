"""Train or continue a ChargerSocket action head on the 60 audited expert episodes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
from contextlib import ExitStack

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy.charger_config import resolve_counts
from policy.charger_action_heads import make_policy
from policy.charger_training import TrainingState, monitoring_loss, seed_training


def install_reference(archive, destination, config):
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == config["upstream_archive_sha256"]
    tag = "ODE-POLICY-" + config["upstream_commit"]
    source = destination / tag
    if not source.exists():
        with zipfile.ZipFile(archive) as packaged:
            assert all(name.startswith(tag + "/") for name in packaged.namelist())
            packaged.extractall(destination)
        patch_losses(source)
        sys.path.insert(0, str(source))
    else:
        sys.path.insert(0, str(source))
    return source


def patch_losses(source):
    # Optional reporting preserves the original objective and the default public API.
    module = source / "ode_policy/policies"
    ode = module / "ode/ode_image_policy.py"
    fm = module / "fm/fm_dit_image_policy.py"
    for path, before, after in (
        (ode, "return pose_loss + self.gripper_loss_weight * grip_loss + side_loss",
         "total = pose_loss + self.gripper_loss_weight * grip_loss + side_loss\n"
         "        if return_components:\n"
         "            return total, dict(joints=pose_loss, gripper=grip_loss, diversity=side_loss)\n"
         "        return total"),
        (fm, 'loss = reduce(loss, "b ... -> b (...)", "mean")',
         "if return_components:\n"
         "            return loss.mean(), dict(joints=loss[..., :7].mean(), gripper=loss[..., 7:].mean())\n"
         '        loss = reduce(loss, "b ... -> b (...)", "mean")'),
    ):
        original = path.read_text()
        assert original.count(before) == 1 and original.count("def compute_loss(self, batch):") == 1
        path.write_text(original.replace("def compute_loss(self, batch):",
                                         "def compute_loss(self, batch, return_components=False):").replace(before, after))

    before_bound = "            if rates is not None:"
    after_bound = (
        '            limit = self.kwargs.get("joint_rate_limit")\n'
        "            if limit is not None:\n"
        "                def f(x, scaled_field=f):\n"
        "                    velocity = scaled_field(x)\n"
        "                    joints = velocity[..., :P].clamp(-limit, limit)\n"
        "                    return torch.cat([joints, velocity[..., P:]], dim=-1)\n"
        + before_bound
    )
    adapted = ode.read_text()
    assert adapted.count(before_bound) == 1
    ode.write_text(adapted.replace(before_bound, after_bound))


from policy.charger_data import ExpertBatches, training_batches


def save(path, payload):
    pending = path.with_suffix(".partial")
    torch.save(payload, pending)
    pending.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Training YAML")
    parser.add_argument("--archive", type=Path, required=True, help="Pinned upstream source ZIP")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--head", choices=("ode", "fm", "dp"), required=True, help="Action head to train")
    parser.add_argument("--device", default="cuda:0", help="Torch device")
    parser.add_argument("--smoke", action="store_true", help="Run three updates and check EMA action sampling")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--continue-from", type=Path, help="Start a new scheduled phase from an existing head")
    mode.add_argument("--resume", type=Path, help="Resume the exact phase from a full training checkpoint")
    parser.add_argument("--additional-updates", type=int, help="Run exactly this many more optimizer steps")
    args = parser.parse_args(argv)
    if (args.continue_from is None) != (args.additional_updates is None):
        parser.error("--continue-from and --additional-updates must be supplied together")
    if args.additional_updates is not None and (args.additional_updates <= 0 or args.smoke):
        parser.error("continuation requires a positive update budget and cannot use --smoke")
    if args.resume is not None and args.smoke:
        parser.error("--resume cannot use --smoke")
    input_config = yaml.safe_load(args.config.read_text())
    config = resolve_counts(input_config, ROOT)
    budget = config.get("total_updates")
    if budget is not None and (not isinstance(budget, int) or budget <= 0):
        parser.error("total_updates must be a positive integer")
    if budget is None:
        assert config["minimum_epochs"] >= 200 and config["plateau_updates"] >= 10000
    assert config["validation_episodes"] == 0
    seed = config["heads"][args.head]["seed"]
    checkpoint = None
    checkpoint_path = args.resume or args.continue_from
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["format"] not in ("charger-action-head-v1", "charger-action-head-v2-e2e") or checkpoint["method"] != args.head:
            parser.error("continuation requires a checkpoint of the same ChargerSocket action head")
        previous = checkpoint["config"]
        matching_keys = ("upstream_commit", "upstream_archive_sha256",
                         "vision_model", "cameras", "history_frames", "execute_steps",
                         "projection_dim", "batch_size")
        if (any(previous[k] != config[k] for k in matching_keys)
                or previous["heads"][args.head] != config["heads"][args.head]):
            parser.error("checkpoint and continuation training settings differ")
        vision_keys = ('spatial_neck', 'pool_grid', 'feature_shape', 'feature_dim', 'spatial_softmax', 'hybrid_spatial', 'cache_dtype', 'max_joint_lag',
                       'state_dim', 'grip_history_frames', 'align_ode_start', 'expert_prefix', 'action_mask', 'image_transport', 'lite_hybrid_spatial')
        if any(previous.get(k) != config.get(k) for k in vision_keys):
            parser.error('checkpoint and continuation visual architectures differ')
        if args.resume is not None and previous != config:
            parser.error("exact resume requires the checkpoint's unchanged training configuration")
    seed_training(seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    output = args.output
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    if config == input_config:
        shutil.copyfile(args.config, output / "training.yml")
    else:
        (output / "training.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copyfile(__file__, output / Path(__file__).name)
    shutil.copyfile(ROOT / "policy/charger_action_heads.py", output / "charger_action_heads.py")
    shutil.copyfile(ROOT / "policy/charger_training.py", output / "charger_training.py")
    for filename in ('charger_config.py', 'charger_spatial.py', 'charger_continuous_ode.py', 'charger_masked_ode.py', 'charger_masked_dp.py', 'charger_combined_spatial_data.py', 'charger_data.py', 'charger_features.py', 'umi_vision.py', 'charger_unfrozen_vision.py', 'charger_raw_data.py'):
        src_file = ROOT / 'policy' / filename
        if src_file.is_file():
            shutil.copyfile(src_file, output / filename)
    source = install_reference(args.archive, output, config)
    e2e_vision = config.get("spatial_neck") == "unfrozen_dinov3_hybrid"
    if e2e_vision:
        from policy.charger_raw_data import RawCombinedExpertBatches, raw_training_batches
        data = RawCombinedExpertBatches(config, args.head)
        batch_stream = raw_training_batches
        updates_per_epoch = int(config.get("updates_per_epoch", 1000))
        ckpt_format = "charger-action-head-v2-e2e"
    elif config.get("combined_spatial_caches"):
        from policy.charger_combined_spatial_data import CombinedSpatialExpertBatches, combined_spatial_batches
        data = CombinedSpatialExpertBatches(config, args.head)
        batch_stream = combined_spatial_batches
        updates_per_epoch = int(config.get("updates_per_epoch", 2000))
        ckpt_format = "charger-action-head-v1"
    else:
        data = ExpertBatches(config, args.head)
        batch_stream = training_batches
        updates_per_epoch = (len(data.times) + config["batch_size"] - 1) // config["batch_size"]
        ckpt_format = "charger-action-head-v1"
    model = (make_policy(config, args.head) if checkpoint is not None else
             make_policy(config, args.head, data.states, data.commands))
    start_update = 0
    if checkpoint is not None:
        if checkpoint["encoder_sha256"] != data.encoder_sha256:
            raise ValueError("checkpoint and feature cache use different frozen encoders")
        model.load_state_dict(checkpoint.get("raw_model", checkpoint["model"]))
        start_update = checkpoint["updates"]
        seed_training(seed + start_update)
    model.to(args.device)
    model.normalizer.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    epoch_origin = start_update if args.continue_from and previous["dataset_root"] != config["dataset_root"] else 0
    phase_start = start_update
    target_update = start_update + args.additional_updates if args.continue_from else budget
    schedule_steps = (target_update - start_update if target_update is not None
                      else config["minimum_epochs"] * updates_per_epoch)
    best, last_improvement, window = None, start_update, []
    if args.resume:
        if "training" not in checkpoint:
            parser.error("exact resume requires full training state; use --continue-from for legacy weights")
        progress = checkpoint["training"]
        if progress.get("complete", False):
            parser.error("this phase is complete; use --continue-from for a new phase")
        phase_start, target_update = progress["phase_start"], progress["target_update"]
        epoch_origin = progress.get("epoch_origin", 0)
        schedule_steps = progress["schedule_steps"]
        best, last_improvement, window = progress["best"], progress["last_improvement"], progress["window"]
    if target_update is not None and start_update >= target_update:
        parser.error("this phase is complete; use --continue-from for a new phase")
    training = TrainingState(model, config, schedule_steps, args.device, checkpoint, resume=bool(args.resume))
    initial_hash = hashlib.sha256()
    for p in parameters:
        initial_hash.update(p.detach().cpu().numpy().tobytes())
    provenance = dict(method=args.head, seed=seed, encoder_sha256=data.encoder_sha256,
                      initialized_sha256=initial_hash.hexdigest(), trainable_parameters=sum(p.numel() for p in parameters),
                      pretrained_action_weights_loaded=checkpoint is not None,
                      updates_per_epoch=updates_per_epoch, source=str(source.resolve()))
    provenance.update(restored=training.restored, phase_start=phase_start, target_update=target_update,
                      mode="resume" if args.resume else "continue" if args.continue_from else "fresh")
    if checkpoint is not None:
        provenance.update(continued_from=str(checkpoint_path.resolve()),
                          checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                          optimizer_restored=training.restored["optimizer"], start_update=start_update,
                          additional_updates=args.additional_updates, target_update=target_update)
    (output / "initialization.json").write_text(json.dumps(provenance, indent=2))
    print(provenance, flush=True)
    epoch, skip_batches = divmod(start_update - epoch_origin, updates_per_epoch)
    update = start_update
    del checkpoint
    columns = ["update", "epoch", "total", "joints", "gripper", "diversity", "monitor",
               "learning_rate", "ema_decay", "smooth_500", "last_improvement"]
    with ExitStack() as stack:
        if hasattr(data, "close"):
            stack.callback(data.close)
        stream = stack.enter_context((output / "loss.csv").open("w", newline="", buffering=1))
        events = None
        if config.get("tensorboard", True):
            from torch.utils.tensorboard import SummaryWriter
            events = SummaryWriter(str(output / "tensorboard"))
            stack.callback(events.close)
            events.add_text("training/config", yaml.safe_dump(config), start_update)
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        done = False
        while not done:
            epoch += 1
            if hasattr(data, "sample_epoch_batches"):
                batches = data.sample_epoch_batches(updates_per_epoch, config["batch_size"], seed, epoch)
            else:
                order = torch.randperm(len(data.times), generator=torch.Generator().manual_seed(seed + epoch))
                batches = order.split(config["batch_size"])
            batches = batches[skip_batches:]
            skip_batches = 0
            if target_update is not None:
                batches = batches[:target_update - update]
            if args.smoke:
                batches = (torch.arange(config["batch_size"]), batches[0], batches[1])
            for batch in batch_stream(data, batches, args.device):
                loss, terms = model.compute_loss(batch, return_components=True)
                lr = training.step(loss, config["gradient_clip"])
                update += 1
                terms = {name: float(value.detach()) for name, value in terms.items()}
                raw = float(loss.detach())
                monitor = monitoring_loss(args.head, terms, config)
                window.append(monitor)
                smooth = ""
                if len(window) == config["plateau_window"]:
                    smooth = sum(window) / len(window)
                    if best is None or best - smooth >= config["plateau_relative_improvement"] * max(abs(best), 1e-8):
                        best, last_improvement = smooth, update
                    window.clear()
                writer.writerow(dict(update=update, epoch=epoch, total=raw, smooth_500=smooth,
                                     last_improvement=last_improvement, monitor=monitor,
                                     learning_rate=lr, ema_decay=training.ema.decay, **terms))
                if events is not None:
                    for name, value in dict(total=raw, monitor=monitor, learning_rate=lr,
                                            ema_decay=training.ema.decay, **terms).items():
                        events.add_scalar("train/" + name, value, update)
            if target_update is not None:
                done = update == target_update
            else:
                done = epoch >= config["minimum_epochs"] and update - last_improvement >= config["plateau_updates"]
            print(f"epoch={epoch} updates={update} last_significant_improvement={last_improvement}", flush=True)
            payload = dict(format=ckpt_format, config=config, method=args.head,
                           vision_preprocessing=getattr(data, 'vision_preprocessing', None),
                           epoch=epoch, updates=update, encoder_sha256=data.encoder_sha256,
                           training=dict(phase_start=phase_start, epoch_origin=epoch_origin, target_update=target_update,
                                         schedule_steps=schedule_steps, complete=done, best=best,
                                         last_improvement=last_improvement, window=list(window)),
                           **training.checkpoint())
            if args.smoke:
                inference = training.ema.averaged_model
                with torch.no_grad():
                    obs = {name: tensor[:1] for name, tensor in batch["obs"].items()}
                    extra = {"a0": batch["action"][:1, config["history_frames"] - 1, :7]} if args.head == "ode" else {}
                    action = inference.predict_action(obs, **extra)["action"]
                    assert action.isfinite().all() and action.shape == (1, config["execute_steps"], 8)
                save(output / "smoke.pt", payload)
                return
            periodic = not done and epoch % config["checkpoint_every_epochs"] == 0
            if periodic or (done and target_update is not None):
                save(output / "latest.pt", payload)
            if done:
                save(output / "policy.pt", payload)


if __name__ == "__main__":
    main()


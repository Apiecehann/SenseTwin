"""Compare a complete free drop to a guided Tap with original radiation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation

from scripts.impact_listening import RATE, replay, report


def capture(original, folder):
    import torch
    from scripts.impact_capture import configure, masses, state
    from sensetwin.sim.backends.newton_pair_force import PairNormalForce

    env = configure(str(original["task"]))
    try:
        z = float(original["release_z_m"][0])
        env.cfg.scene.specimen.init_state.pos = (.48, .11, z)
        env.reset(seed=42, env_ids=[0])
        manager = env.sim.physics_manager
        meter = PairNormalForce(
            manager, ("AudioSpecimen",), ("AudioSupport",), 1, env.device)
        model = manager.get_model()
        dt = float(env.cfg.sim.dt)
        mass, board = list(masses(model))
        body = env.scene["specimen"]
        handle = torch.zeros((1, 1, 3), device=env.device)
        rows = []
        with torch.inference_mode():
            for i in range(len(original["trials"][0])):
                tip = state(env, "specimen")
                before = torch.cat([tip, state(env, "support")])
                handle[0, 0, 2] = command(i * dt, z, mass, tip)
                wrench = body.permanent_wrench_composer
                wrench.set_forces_and_torques_index(
                    forces=handle, is_global=True)
                body.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(dt)
                rows.append(torch.cat([
                    before, meter.read(), handle[0, 0, 2:]]))
        trace = torch.stack(rows).cpu().numpy()
        np.savez_compressed(
            folder / "capture.npz", trials=trace[None, :, :-1],
            handle_n=trace[None, :, -1], dt=dt, masses=[mass, board],
            task=original["task"], device=str(model.device), seed=42,
            support_m=original["support_m"], support_prior="wood_medium",
            release_z_m=[z])
    finally:
        env.close()


def command(t, z, mass, tip):
    # Blend from a light push to a critically damped return over 10 ms.
    blend = np.clip((t - .083) / .010, 0., 1.)
    restore = mass * (9.81 + 18**2 * (z - tip[2]) - 36 * tip[9])
    return -.1 * (1 - blend) + blend * restore.clamp(-12, 12)


def clearance(trace):
    # Project all vertices of the actual beveled mesh onto the board normal.
    from sensetwin.content.audio_geometry.tap import BOARD_SIZE, striker_mesh

    normal = Rotation.from_quat(trace[:, 16:20]).apply([0., 0., 1.])
    height = ((trace[:, :3] - trace[:, 13:16]) * normal).sum(axis=1)
    local = Rotation.from_quat(trace[:, 3:7]).inv().apply(normal)
    vertices, _ = striker_mesh()
    return height + (local @ vertices.T).min(axis=1) - BOARD_SIZE[2] / 2


def diagnostics(trace, dt, index):
    from scripts.impact_work import moving_contacts

    gap = clearance(trace)
    velocity = trace[:, 9] - trace[:, 22]
    strikes = list(moving_contacts(trace))
    end = strikes[1][0] if len(strikes) > 1 else len(trace)
    a, b = strikes[0]
    return dict(
        release_start_s=index * dt * len(trace),
        release_end_s=(index + 1) * dt * len(trace),
        board_excursion_m=np.ptp(trace[:, 15]),
        first_peak_clearance_m=gap[b:end].max(),
        final_clearance_m=gap[-1],
        events=[dict(
            onset_s=i * dt, contact_s=(j - i) * dt,
            approach_m_s=-velocity[i], exit_m_s=velocity[j],
            effective_e=-velocity[j] / velocity[i])
            for i, j in strikes])


def validate(source):
    trace, = source["trials"].astype(float)
    force, = source["handle_n"].astype(float)
    loaded = np.flatnonzero(trace[:, -1])
    if not len(loaded) or np.any(np.diff(loaded) != 1):
        raise ValueError("Expected exactly one uninterrupted contact")
    acceleration = np.diff(trace[:, 9]) / float(source["dt"])
    net = source["masses"][0] * (acceleration + 9.81)
    error = abs(net - trace[:-1, -1] - force[:-1]).max()
    if not error < .1:
        raise ValueError("Inconsistent handle and contact loads")
    return dict(
        peak_handle_n=abs(force).max(), max_balance_error_n=error,
        handle_at_contact_n=force[loaded[0]],
        handle_at_unloading_n=force[loaded[-1]])


def save(path, source, result, gain, archive, details):
    wave, ledger = result
    info = report(source, ledger, wave, gain)
    if "handle_n" in source:
        info["assumptions"] = (
            "Vertical handle force only, no fingers. Empirical wood "
            "radiation as in v1. Uncalibrated mono.")
    wavfile.write(path, RATE, np.rint(32767 * gain * wave).astype("<i2"))
    info.update(details,
                capture_sha256=sha256(archive.read_bytes()).hexdigest(),
                wav_sha256=sha256(path.read_bytes()).hexdigest())
    target = path.with_suffix(".json")
    target.write_text(json.dumps(info, indent=2, allow_nan=False))


def compare(original, folder, archive):
    free = dict(original)
    free["trials"] = original["trials"][:1]
    free["release_z_m"] = original["release_z_m"][:1]
    baseline = replay(free)
    guided_path = folder / "capture.npz"
    with np.load(guided_path) as guided:
        details = validate(guided)
        details["stroke"] = diagnostics(
            guided["trials"][0].astype(float), float(guided["dt"]), 0)
        stroke = replay(guided)
        gain = .5 / max(abs(stroke[0]).max(), abs(baseline[0]).max())
        save(folder / "audio.wav", guided, stroke, gain, guided_path, details)
    stats = [diagnostics(t.astype(float), float(original["dt"]), i)
             for i, t in enumerate(original["trials"])]
    save(folder / "free.wav", free, baseline, gain, archive,
         dict(original_releases=stats, selected_release=0))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    folder = args.folder.with_name("tap_v3")
    folder.mkdir(exist_ok=True)
    with np.load(args.folder / "capture.npz") as original:
        if args.capture:
            capture(original, folder)
        compare(original, folder, args.folder / "capture.npz")


if __name__ == "__main__":
    main()

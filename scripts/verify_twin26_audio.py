"""Verify stored audio and test pre-action time boundaries using in-memory interventions only."""

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensetwin.envs.sim2real_bench.current import digest, read
from sensetwin.envs.sim2real_bench.multimodal.archive import RAW_AUDIO_GROUPS
from sensetwin.envs.sim2real_bench.multimodal.dimm_data import AUDIO, energy_samples, synthesize
from sensetwin.envs.sim2real_bench.multimodal.pipeline import publish
from sensetwin.envs.sim2real_bench.multimodal.signals import MATERIALS, contact_audio, pre_action_mel


def check_boundaries(wave, features, offset):
    """Perturb the very first forbidden sample. Require identical history and a changed next observation."""
    n = len(features)
    if offset not in (0, 1) or len(wave) != (n + offset) * 1600 or n < 4:
        raise ValueError("Inconsistent audio origin")
    real = pre_action_mel(wave)[offset:]
    if features.shape != real.shape or not np.allclose(real, features, atol=1e-6, rtol=0):
        raise ValueError("Stored Mel feature differs from causal recomputation")
    checked = []
    for decision in (0, n // 2, n - 2):
        cut = (decision + offset) * 1600
        modified = wave.copy()
        modified[cut] += 0.5
        changed = pre_action_mel(modified)[offset:]
        if not np.array_equal(real[: decision + 1], changed[: decision + 1]) or np.array_equal(
            real[decision + 1], changed[decision + 1]
        ):
            raise ValueError("Mel clock leaks a future sample or ignores the next packet")
        checked.append(dict(step=decision, first_forbidden_pcm=int(cut)))
    return checked


def driver(ep, code, source, n):
    if source == "worldsonus_modal_force_input":
        forces = ep["native/normal_load_N"][:]
        return forces, 30, lambda x: contact_audio(x, MATERIALS[code])[0]
    if code == "D01":
        from sensetwin.envs.sim2real_bench.multimodal import stack_data

        if source == stack_data.AUDIO:
            data = ep["native/stack/driver"][:]
            prefix = data[:stack_data.SUB]
            return data[stack_data.SUB:], stack_data.HZ, lambda x: stack_data.synthesize(np.concatenate((prefix, x)))
    if code == "T05":
        from sensetwin.envs.sim2real_bench.multimodal import swipe_data

        if source == swipe_data.AUDIO:
            return ep["native/swipe_pads"][:], 120, swipe_data.synthesize
    if code == "T03":
        from sensetwin.envs.sim2real_bench.multimodal import wipe_data

        if source == wipe_data.AUDIO:
            return ep["native/wipe/loads"][:], wipe_data.RATE, wipe_data.synthesize
    if code == "T02":
        from sensetwin.envs.sim2real_bench.multimodal import pdu_data

        if source == pdu_data.AUDIO:
            return ep["native/pdu/loads"][:], pdu_data.RATE, pdu_data.synthesize
    if code == "O02" and source == AUDIO:
        return ep["native/dimm/trace"][:], 4000, lambda x: synthesize(energy_samples(x))
    if code == "O05" and source in (
        "O05_nominal_causal_modal_full_4kHz_sample_hold",
        "O05_dual_piper_contact_modal_4kHz",
    ):
        sys.path.insert(0, str(ROOT / "sensetwin/envs/sim2real_bench/multimodal"))
        try:
            from mouse import microphone
        finally:
            sys.path.pop(0)
        key = "native/cell/force" if source == "O05_dual_piper_contact_modal_4kHz" else "native/force_stream"
        return ep[key][:], 4000, lambda x: microphone(x, n)
    raise ValueError("Unknown physical audio source")


def tool_delivery(sec, coupled):
    """Distinguish sample-level causality from the completion of each O01 block."""
    cutoff = np.arange(1, len(sec) + 1) * 1600
    finish = ((cutoff + 479) // 480) * 480
    wait = np.maximum(0, finish - np.rint(sec * 48000).astype(np.int64))
    if coupled and (np.any(wait) or not np.allclose(sec * 48000 - cutoff, 320, atol=1e-8, rtol=0)):
        raise ValueError("O01 decisions precede block delivery or changed latency")
    return dict(
        block_samples=480,
        late_decisions=int(np.count_nonzero(wait)),
        max_wait_samples=int(wait.max()),
        complete_blocks=not bool(wait.any()),
    )


def verify_source(ep, code):
    mic = ep["observation.sensors/audio:mic"]
    source = mic.attrs["source"]
    wave = mic["waveform"][:]
    n = len(ep["timestamp"])
    if mic.attrs["sample_rate"] != 48000 or len(wave) != 1600 * n or not np.isfinite(wave).all():
        raise ValueError("Unexpected audio length or sample rate")
    offset = 0
    force_check = None
    if code in RAW_AUDIO_GROUPS:
        offset = 1
        full = ep["native/" + RAW_AUDIO_GROUPS[code] + "/pcm"][: (n + 1) * 1600].astype("f") / 32768
        if not np.array_equal(full[1600:], wave):
            raise ValueError("Native PCM and archived packets disagree")
    else:
        full = wave
        forces, hz, run = driver(ep, code, source, n)
        if not np.array_equal(run(forces), wave):
            raise ValueError("Physical audio driver could not reproduce the archived waveform")
        # Suppress later forces in a private copy at a decision with subsequent sound.
        # The second trial must differ so that an all-silent channel cannot pass.
        for i in (n // 2, n // 4, 1):
            begin = i * hz // 30
            altered = forces.copy()
            if source == AUDIO:
                altered[begin:, 15:23] = 0.0
                altered[begin:, 35] = 0.0
            else:
                altered[begin:] = 0.0
            changed = run(altered)
            if not np.array_equal(changed[: i * 1600], wave[: i * 1600]):
                raise ValueError("Later contact changed past PCM")
            differs = np.flatnonzero(changed != wave)
            if len(differs):
                force_check = dict(
                    decision=i, driver_hz=hz, cut_tick=begin, first_changed_sample=int(differs[0])
                )
                break
        if not force_check:
            raise ValueError("No sensitivity to contact found")
    checks = check_boundaries(full, mic["values"][:], offset)
    timing = {}
    if code == "O01":
        timing["native_delivery"] = tool_delivery(ep["timestamp"][:], "driver" in ep["native"])
    return dict(
        code=code,
        source=source,
        steps=n,
        history_packets=offset,
        pcm_checks=checks,
        force_check=force_check,
        **timing,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".json" or any(
        args.output.resolve().is_relative_to(p.resolve()) for p in args.folders
    ):
        parser.error("Keep audit output outside the input directories")
    records = {}
    geometry = []
    for folder in args.folders:
        for file in sorted((folder / "progress").glob("*.json")):
            doc = read(file)
            for name, report in doc["episodes"].items():
                code = doc["code"]
                if not report.get("loadable"):
                    continue
                if Path(name).name != name or Path(code).name != code:
                    raise ValueError("Invalid episode")
                path = folder / "shards" / f"{code}-{name}.h5"
                sha = digest(path)
                if report["sha256"] != sha or report != read(path.with_suffix(".json")) or sha in records or sha in geometry:
                    raise ValueError("Unverified or repeated shard")
                with h5py.File(path, "r") as h:
                    if json.loads(h.attrs["manifest"])["source"] != report["source"]:
                        raise ValueError("Source mismatch")
                    if report.get("modality_requirement") == "geometry_only":
                        from sensetwin.envs.sim2real_bench.multimodal.archive import check_geometry_profile

                        check_geometry_profile(h, report)
                        geometry.append(sha)
                        continue
                    records[sha] = verify_source(h["episode_0000"], code)
                print(folder.name, path.name, "ok", flush=True)
    if not records and not geometry:
        raise ValueError("No audio records")
    publish(
        args.output,
        dict(
            records=records,
            **({"geometry_only": geometry} if geometry else {}),
            frames=sum(r["steps"] for r in records.values()),
            probes=sum(len(r["pcm_checks"]) for r in records.values()),
            force_trials=sum(r["force_check"] is not None for r in records.values()),
        ),
    )


if __name__ == "__main__":
    main()

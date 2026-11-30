"""Build the versioned action-mask sidecar for the audited recovery demonstrations."""
import argparse
import hashlib
from tempfile import NamedTemporaryFile
import csv
import json
from pathlib import Path
import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def build_episode_mask(ep_meta, actions_np):
    rows = list(csv.DictReader(Path(ep_meta['trace']).open()))
    n = len(rows)
    assert n == len(actions_np) == ep_meta['frames']
    task_cfg = yaml.safe_load(Path(ep_meta['task']).read_text())
    support_xy = np.array(task_cfg.get('support_xy', [0.42, 0.14]), dtype=np.float64)
    kind = ep_meta['kind']
    target_touch = {'direct': 0, 'probe': 1, 'takeover': 1, 'double': 2}[kind]

    plug_xy = np.array([[float(r['plug_x']), float(r['plug_y'])] for r in rows], dtype=np.float64)
    dist_xy_mm = np.linalg.norm(plug_xy - support_xy[None, :], axis=1) * 1000.0
    force_N = np.array([float(r['force_N']) for r in rows], dtype=np.float64)

    mask = np.zeros(n, dtype=bool)
    for t, r in enumerate(rows):
        label, stage, phase, touches = r['label'], r['stage'], r['phase'], int(r['touches'])
        if kind == 'direct':
            mask[t] = True
        elif kind == 'takeover':
            # Supervise only the expert recovery tail starting at unload
            mask[t] = (touches == 1) and (label == 'recovery')
        elif kind in ('probe', 'double'):
            if touches == 0:
                if phase in ('pickup', 'lift_upright'):
                    mask[t] = True
                elif phase == 'align_above' and dist_xy_mm[t] > 40.0:
                    # Include coarse table-crossing transfer well before socket approach
                    mask[t] = True
            elif touches == target_touch and label == 'recovery':
                # Supervise the complete clean final recovery: unload -> realign -> insert -> release -> withdraw
                mask[t] = True

    # Trim pure stationary pre-release arm+gripper dwell runs (keep last 2 frames before motion resumes).
    # IMPORTANT: Do NOT touch pickup gripper closing ramps where |dg| > 1e-4, and do NOT touch release (g > 0).
    d_arm = np.zeros(n, dtype=np.float64)
    d_grip = np.zeros(n, dtype=np.float64)
    d_arm[1:] = np.abs(actions_np[1:, :7] - actions_np[:-1, :7]).max(axis=1)
    d_grip[1:] = np.abs(actions_np[1:, 7] - actions_np[:-1, 7])

    pure_dwell = (
        mask
        & (actions_np[:, 7] < -0.5)
        & (d_arm < 2.5e-4)
        & (d_grip < 1.0e-4)
        & (force_N < 0.5)
    )
    pure_dwell[0] = False

    # Find contiguous runs of pure_dwell and keep at most the last 2 frames of each run
    t = 0
    dwell_trimmed = 0
    while t < n:
        if not pure_dwell[t]:
            t += 1
            continue
        end = t
        while end < n and pure_dwell[end]:
            end += 1
        # If this dwell run sits right before a False boundary, drop ALL of it so we never supervise stopping into a mask cutoff!
        if end < n and not mask[end]:
            mask[t:end] = False
            dwell_trimmed += (end - t)
        elif end - t > 2:
            mask[t:end - 2] = False
            dwell_trimmed += (end - 2 - t)
        t = end

    # Also ensure no supervised segment ends with stationary arm frames right before a False boundary
    for t in range(n - 2, -1, -1):
        if mask[t] and not mask[t + 1] and d_arm[t] < 2.5e-4 and actions_np[t, 7] < 0:
            mask[t] = False
            dwell_trimmed += 1

    return mask, dwell_trimmed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset-root', type=Path, default=ROOT / 'runs/charger-experts-diverse-100', help='Audited recovery dataset')
    parser.add_argument('--audit-output', type=Path, default=ROOT / 'temp/charger-v5-mask-audit.json', help='Mask audit summary')
    args = parser.parse_args()
    base = args.dataset_root
    masks = {}
    audit = json.loads((base / 'audit.json').read_text())
    h5_path = base / 'dataset/franka_panda.h5'

    stats = dict(
        episodes=len(audit['episodes']),
        total_frames=0,
        old_supervised=0,
        v2_supervised=0,
        dwell_trimmed=0,
        pickup_ramp_preserved_check=0,
        final_unloads_preserved=0,
        table_crossings_supervised_episodes=0,
        valid_prefix_windows_chunk8=0,
    )

    with h5py.File(h5_path, 'r') as h5:
        for idx, ep in enumerate(audit['episodes']):
            grp = h5[f'episode_{idx:04d}']
            actions_np = np.asarray(grp['action'], dtype=np.float64)
            old_mask = np.asarray(grp['supervised_action'], dtype=bool)
            v2_mask, trimmed = build_episode_mask(ep, actions_np)

            # Verify pickup gripper ramp (-0.80 < g < 0.95) is 100% preserved on non-takeover episodes
            if ep['kind'] != 'takeover':
                ramp = (np.arange(len(actions_np)) < 300) & (actions_np[:, 7] < 0.95) & (actions_np[:, 7] > -0.99)
                assert v2_mask[ramp].all(), f"Pickup ramp lost on episode {idx} ({ep['seed']})"
                stats['pickup_ramp_preserved_check'] += 1
                # Verify table crossing has >100 supervised frames in align_above
                rows = list(csv.DictReader(Path(ep['trace']).open()))
                align_sup = sum(v2_mask[t] for t, r in enumerate(rows) if r['phase'] == 'align_above')
                assert align_sup >= 150, f"Too few align_above frames ({align_sup}) on {ep['seed']}"
                stats['table_crossings_supervised_episodes'] += 1

            # Verify final unload start frame is supervised on all recovery episodes
            if ep['kind'] != 'direct':
                last_ev = ep['events'][-1]
                u_row = last_ev['unload_row']
                assert v2_mask[u_row:u_row + 15].all(), f"Final unload not supervised on {ep['seed']}"
                stats['final_unloads_preserved'] += 1

            assert json.loads(grp.attrs['meta'])['seed'] == ep['seed']
            if 'supervised_action_v2' in grp:
                np.testing.assert_array_equal(v2_mask, grp['supervised_action_v2'][:])
            masks[f'episode_{idx:04d}'] = v2_mask

            windows = np.lib.stride_tricks.sliding_window_view(v2_mask, 8)
            stats['valid_prefix_windows_chunk8'] += int(windows[:, 0].sum())
            stats['total_frames'] += len(v2_mask)
            stats['old_supervised'] += int(old_mask.sum())
            stats['v2_supervised'] += int(v2_mask.sum())
            stats['dwell_trimmed'] += int(trimmed)

    masks['seeds'] = np.array([ep['seed'] for ep in audit['episodes']], dtype=np.int64)
    masks['audit_sha256'] = np.array(hashlib.sha256((base / 'audit.json').read_bytes()).hexdigest())
    destination = h5_path.with_name('supervised_action_v2.npz')
    with NamedTemporaryFile(dir=destination.parent, suffix='.partial', delete=False) as stream:
        pending = Path(stream.name)
        np.savez_compressed(stream, **masks)
    pending.replace(destination)
    out_audit = args.audit_output
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()

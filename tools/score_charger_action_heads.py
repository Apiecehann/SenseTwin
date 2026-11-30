"""Compare seating, legacy and physical errors from recordings (docs/09-policy §18c)."""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deps.charger_assets import PIN_CORNER_RADIUS
from hardware.kinematics import quat_to_matrix
from recording import read_recording
from tasks.daily_manipulation.rigid_mdp import charger_pins_fit, conditions


def held_success(mask, required):
    """Require consecutive samples, not the total number of passing frames."""
    if required < 1:
        raise ValueError('A positive hold duration is required')
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, dtype=bool), False]))
    lengths = edges[1::2] - edges[::2]
    qualified = np.flatnonzero(lengths >= required)
    first = int(edges[2 * qualified[0]] + required - 1) if len(qualified) else None
    return dict(success=first is not None, first_success_row=first,
                longest_passing_frames=int(max(lengths, default=0)), required_frames=required)


def score_terminal_hold(mask, required, events, last_step, *, same_predicate):
    """Recover the missing post-action sample only from its own terminal success event."""
    score = held_success(mask, required)
    score['source'] = 'pre_step'
    score['terminal_sample_unobserved'] = False
    if score['success'] or len(events) != 1:
        return score
    event = events[0]
    if not (event.success and event.step == last_step and event.length == len(mask)
            and event.extra.get('first_success_step') == len(mask)
            and event.extra.get('terminated')):
        return score
    tail = required - 1
    if tail and (len(mask) < tail or not np.all(mask[-tail:])):
        return score
    score['terminal_sample_unobserved'] = True
    if same_predicate:
        score.update(success=True, source='online_terminal_event')
    else:
        score['source'] = 'alternate_predicate_terminal_unobserved'
    return score


def first_open_error(gripper, displacement, lifted):
    """Height over the seated goal at the first opening command near the socket."""
    near = np.linalg.norm(displacement[:, :2], axis=1) < .020
    opened = (gripper[:-1] <= 0) & (gripper[1:] > 0)
    rows = np.flatnonzero(opened & near[1:] & lifted[1:]) + 1
    if not len(rows):
        return None
    row = int(rows[0])
    return dict(row=row, height_above_goal_mm=float(displacement[row, 2]) * 1000)


def physical_finish(height, opening, clearance):
    return dict(success=bool(height < .061 and opening > .9 and clearance > .130),
                final_height_mm=height*1000, final_open_ratio=opening, final_clearance_mm=clearance*1000)


def select_replan(comparisons):
    metrics = {}
    for steps, results in comparisons.items():
        if sorted(row['seed'] for row in results) != list(range(20363114, 20363119)):
            raise ValueError('Step selection requires all five fixed benchmark A seeds')
        if any(row['online_seating'] is None for row in results):
            raise ValueError('Step selection requires the online seating predicate')
        metrics[steps] = dict(online_seating=sum(row['online_seating'] for row in results),
                              physical=sum(row['physical']['success'] for row in results),
                              median_final_3d_mm=float(np.median([row['final_3d_mm'] for row in results])))
    if set(metrics) != {4, 8}:
        raise ValueError('Both replanning intervals must be evaluated')
    def rank(k):
        m = metrics[k]
        return m['online_seating'], m['physical'], -m['median_final_3d_mm'], k == 4
    return dict(metrics=metrics, replan_steps_B=max(metrics, key=rank), tie_break=4)


def score_recording(path):
    cfg = SimpleNamespace(**json.loads(path.with_name('config.json').read_text()))
    if cfg.interaction != 'charger':
        raise ValueError('This scorer requires a ChargerSocket recording')
    recording = read_recording(path)
    state = recording.channels['observation/privileged.scene_state']
    if state.shape[1] != 1:
        raise ValueError('Expected one independent test layout per recording')
    frames = torch.from_numpy(state[:, 0].copy())
    columns = recording.identity['spec']['metadata']['metric_fields']
    values = {name: frames[:, column] for name, column in columns.items()}
    rotation = quat_to_matrix(frames[:, 3:7])
    # scene_state object positions are already relative to each environment origin.
    displacement = frames[:, :3] - frames.new_tensor(cfg.goal_position)
    from tasks.daily_manipulation.charger_geometry import socket_frame
    support = torch.from_numpy(recording.channels['scene/support/pose'][:, 0].copy())
    rotation, local_displacement = socket_frame(support, rotation, displacement)
    if getattr(cfg, 'support_yaw', 0.):
        values['yaw_cosine'] = rotation[:, 0, 0]
    error = displacement.norm(dim=1)
    torch.testing.assert_close(error, values['position_error'], atol=1e-6, rtol=1e-5)
    xy = displacement[:, :2].norm(dim=1)
    required = max(1, math.ceil(math.nextafter(cfg.episode['success_hold_s'] * recording.fps, -math.inf)))
    result = dict(recording=str(path), frames=len(frames), fps=recording.fps,
                  min_xy_mm=float(xy.min()) * 1000, final_xy_mm=float(xy[-1]) * 1000,
                  min_3d_mm=float(error.min()) * 1000, final_3d_mm=float(error[-1]) * 1000,
                  min_xy_row=int(xy.argmin()), min_3d_row=int(error.argmin()),
                  final_position_mm=(frames[-1, :3] * 1000).tolist())
    result['physical'] = physical_finish(float(frames[-1,2]), float(values['open_ratio'][-1]),
                                         float(values['tool_clearance'][-1]))
    nearest = result['min_xy_row']
    result['at_min_xy'] = dict(height_above_goal_mm=float(displacement[nearest, 2]) * 1000,
                               support_force_N=float(values['support_force'][nearest]))
    result['max_plug_rise_mm'] = float(frames[:, 2].max() - frames[0, 2]) * 1000
    gripper = recording.channels['robot/action/gripper'][:, 0, 0]
    result['first_open_near_socket'] = first_open_error(gripper, displacement.numpy(), values['lifted'].numpy() > .5)
    online_mode = 'seating' if getattr(cfg, 'charger_success_by_seating', False) else 'legacy'
    events = recording.episodes_of(0)
    result['online_seating'] = bool(events[0].success) if online_mode == 'seating' and len(events) == 1 else None
    for mode, radius in (('legacy', 0.), ('seating', PIN_CORNER_RADIUS)):
        cfg.charger_success_by_seating = mode == 'seating'
        values['geometry_valid'] = charger_pins_fit(rotation, local_displacement, corner_radius=radius)
        if mode == 'seating':
            result['at_min_xy']['rounded_pins_fit'] = bool(values['geometry_valid'][nearest])
        mask = torch.stack(list(conditions(cfg, values).values())).all(dim=0).numpy()
        score = score_terminal_hold(mask, required, events, int(recording.steps[-1]),
                                    same_predicate=mode == online_mode)
        if score['source'] == 'online_terminal_event':
            score['first_success_s'] = len(frames) / recording.fps
        row = score['first_success_row']
        if row is not None:
            score.update(first_success_s=row / recording.fps, xy_mm=float(xy[row]) * 1000,
                         error_3d_mm=float(error[row]) * 1000)
        result[mode] = score
    return result


def score_evaluation(directory):
    summary = json.loads((directory / 'summary.json').read_text())
    results = []
    for entry in summary['results']:
        row = dict(seed=entry['seed'], **score_recording(Path(entry['model']) / 'recording.rrd'))
        if summary.get('charger_success_by_seating') and row['online_seating'] != entry['success']:
            raise ValueError(f"Recording and online summary differ for seed {entry['seed']}")
        results.append(row)
        print(json.dumps(dict(evaluation=str(directory), **row)), flush=True)
    if len(results) != summary['episodes'] or len({row['seed'] for row in results}) != len(results):
        raise ValueError('Evaluation contains missing or duplicate test seeds')
    return dict(evaluation=str(directory), episodes=len(results), results=results,
                physical_success_rate=sum(row['physical']['success'] for row in results)/len(results),
                online_seating_rate=(sum(row['online_seating'] for row in results)/len(results)
                                     if all(row['online_seating'] is not None for row in results) else None),
                **{mode + '_success_rate': sum(row[mode]['success'] for row in results) / len(results)
                   for mode in ('seating', 'legacy')})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--evaluations', type=Path, nargs='+', required=True,
                        help='Evaluation directories containing summary.json')
    parser.add_argument('--output', type=Path, required=True, help='New JSON comparison output')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite an existing physical comparison')
    torch.set_num_threads(4)
    rows = [score_evaluation(path) for path in args.evaluations]
    seeds = [{row['seed'] for row in experiment['results']} for experiment in rows]
    if any(current != seeds[0] for current in seeds):
        raise ValueError('Comparisons must use the same independent test seeds')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == "__main__":
    main()

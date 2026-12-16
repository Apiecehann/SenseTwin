"""Optional Twin26 collection protocol. No simulator imports, no policy inputs.

A slot is assigned a stratum before execution. Failed demonstrations can only
be replaced in the same stratum. A seed plan does not constitute a rollout.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from hashlib import blake2s
from itertools import permutations

import numpy as np

from sensetwin.envs.sim2real_bench.catalog import COLLECTION_SPLITS as SPLITS, native_task_code

PROTOCOL = "twin26.collection.v2"
# Keep the original test range so old and new test draws remain reproducible.
_SEED_OFFSET = {"train": 0, "test": 1_400_000_000}
# The keys refer to the registered native tasks, not the newer preview assets.
AXES = {
    "D01": ("base_y", 2), "D02": ("mug_y", 2), "D03": ("shelf_y", 2),
    "D04": ("block_y", 2), "D05": ("stem_x", 2), "D06": ("red_cap_x", 2),
    "D07": ("case_y", 2), "D08": ("frame_yaw", 2),
    "T01": ("rest_face", 2), "T02": ("offset_quadrant", 4),
    "T03": ("tilt_sign", 2), "T04": ("socket_quadrant", 4),
    "T05": ("reader_yaw", 2), "T06": ("snag_third", 3),
    "T07": ("box_y", 2), "T08": ("breakaway_third", 3),
    "A01": ("prefill_flow", 9), "A02": ("count", 4), "A03": ("permutation", 6),
    "A05": ("pitch_band_and_sign", 6),
    "O01": ("washer_third", 3), "O02": ("jack_yaw", 2),
    "O03": ("lid_offset_quadrant", 4), "O04": ("jack_yaw", 2),
    "O05": ("jack_yaw", 2),
}
PERMS = tuple(permutations((0, 1, 2)))
# Positive values are in metres. These are spawn centres, not task targets.
CENTRES = {
    "D01": ("block_base", 1, 0.), "D02": ("mug", 1, .130),
    "D03": ("bookshelf", 1, -.025), "D04": ("block", 1, .195),
    "D05": ("rose", 0, .445), "D06": ("cap_red", 0, .375),
    "D07": ("case", 1, .149), "T07": ("base", 1, 0.),
}
# Unresolved evidence must remain visible even if the legacy check and all
# additional necessary conditions pass.
CAVEATS = {
    "D01": "fixed_roles_not_language_orders", "D02": "native_rack_not_upper_only",
    "D03": "tier_slot_bound_to_variant", "D04": "no_left_right_goal",
    "D06": "controller_seat", "D07": "controller_fold",
    "D08": "no_independent_dual_hook_contact",
    "T03": "native_board_angles", "T04": "native_short_thread",
    "T05": "mechanical_only", "T06": "native_snag_model",
    "A01": "parcel_model", "A02": "legacy_dosing_and_heard",
    "A03": "legacy_guess_and_strokes", "A05": "legacy_phase_and_view",
    "O01": "reduced_axial_drive", "O02": "kinematic_wings",
    "O03": "legacy_single_arm_lid_proxy", "O04": "kinematic_card_and_head",
    "O05": "kinematic_spring_and_button",
}


def task_code(task_id):
    code = native_task_code(task_id)
    if code == "A04":
        raise ValueError("Native A04 is spatula, not coffee. Use tasks/A04/mill-v2 for coffee.")
    if code not in AXES:
        raise ValueError(f"No collection v2 definition for {task_id}")
    return code


def _interval(x, low, high, n):
    if not low <= x <= high:
        raise ValueError(f"outside sampler range: {x} in [{low}, {high}]")
    return min(n - 1, int(n * (x - low) / (high - low)))


def pour_ticks(seed):
    """One of 2/3/4 control ticks per parcel, independent of prefill sampling."""
    raw = blake2s(f"{PROTOCOL}/flow/{seed}".encode(), digest_size=4).digest()
    return 2 + int.from_bytes(raw, "big") % 3


def cell(code, spec):
    p = spec.params
    if code in CENTRES:
        name, i, centre = CENTRES[code]
        return int(spec.entity_poses[name][i] >= centre)
    if code in ("D08", "T05", "O02", "O04", "O05"):
        key = {"D08": "frame_yaw", "T05": "reader_yaw_deg"}.get(code, "jack_yaw_deg")
        return int(p[key] >= 0)
    if code == "T01":
        return ("bridge_up", "bowl_up").index(p["pose_mode"])
    if code in ("T02", "O03"):
        x, y = p["insert_offset_mm" if code == "T02" else "perch_dxy"]
        return 2 * int(x >= 0) + int(y >= 0)
    if code == "T03":
        return int(p["tilt_deg"] >= 0)
    if code == "T04":
        return _interval(p["socket_thread_yaw"], -math.pi, math.pi, 4)
    if code == "T06":
        return _interval(p["snag_y_frac"], .35, .65, 3)
    if code == "T08":
        return _interval(p["breakaway_nm"], .08, .125, 3)
    if code == "A01":
        return 3 * (0, 2, 4).index(p["pre_fill_drops"]) + pour_ticks(spec.seed) - 2
    if code == "A02":
        return (1, 2, 3, 4).index(p["n_target"])
    if code == "A03":
        return PERMS.index(tuple(p["contents"]))
    if code == "A05":
        return 2 * _interval(p["target_hz"], 388, 460, 3) + int(p["initial_cents"] > 0)
    if code == "O01":
        return _interval(p["hidden_washer_m"], .002, .005, 3)
    raise ValueError(code)


def checked_spec(spec, seed, variant):
    """Verify raw reset draws before any controller mutates the context."""
    if spec.seed != seed or spec.variant_id != variant:
        raise ValueError("sampled seed/variant does not match requested reset")
    for name, pose in spec.entity_poses.items():
        if len(pose) != 7 or abs(np.linalg.norm(pose[3:]) - 1.) > 1e-4:
            raise ValueError(f"bad pose: {name}")
    if not (spec.speed_scale > 0 and spec.light_scale > 0):
        raise ValueError("non-positive speed or light scale")
    values = json.loads(json.dumps(asdict(spec), allow_nan=False, sort_keys=True,
                                  default=lambda x: x.tolist()))
    return values


@dataclass(frozen=True)
class Draw:
    slot: int
    attempt: int
    cell: int
    seed: int
    spec: dict


class Quotas:
    """One geometry per instance. Each slot gets a disjoint stream of retries."""

    def __init__(self, task, variant, split, base_seed, need, retries, *, prior_slots=0):
        self.code = task_code(task.task_id)
        self.task = task
        self.variant = variant
        self.split = split
        self.axis, self.count = AXES[self.code]
        if split not in SPLITS or need < 1 or retries < 1 or base_seed < 0:
            raise ValueError("invalid split, budget or seed")
        self.retries = retries
        self.base_seed = base_seed
        # A rotating offset spreads surplus across variants, notably A03 (3 x 6).
        self.offset = (base_seed + prior_slots) % self.count
        self.pending = deque((i, 0, (i + self.offset) % self.count) for i in range(need))
        self.used = set()

    def draw(self):
        slot, attempt, target = self.pending.popleft()
        # Rejection sampling only uses reset draws. Physics outcomes cannot
        # change the episode seed of any other slot.
        prefix = f"{PROTOCOL}/{self.base_seed}/{self.task.task_id}/{self.variant}/{slot}/{attempt}/"
        for trial in range(512):
            bits = int.from_bytes(blake2s((prefix + str(trial)).encode(), digest_size=4).digest(), "big")
            seed = (bits % 700_000_000) + _SEED_OFFSET[self.split]
            if seed in self.used:
                continue
            spec = self.task.sample_episode(np.random.default_rng(seed), self.variant, seed)
            if cell(self.code, spec) == target:
                self.used.add(seed)
                return Draw(slot, attempt, target, seed, checked_spec(spec, seed, self.variant))
        raise RuntimeError(f"{self.code} variant {self.variant} unreachable {self.axis} cell {target}")

    def finish(self, draw, passed):
        if not passed and draw.attempt + 1 < self.retries:
            self.pending.append((draw.slot, draw.attempt + 1, draw.cell))


def summarize(rows):
    """Count failed attempts as well as quota deficits. Not a policy success rate."""
    groups = defaultdict(Counter)
    reasons = Counter()
    for r in rows:
        v = r["metrics"]["collection_v2"]
        key = f"v{r['variant_id']}/{v['axis']}/{v['cell']}"
        c = groups[key]
        c["requested"] += int(v["retry"] == 0)
        c["attempts"] += 1
        c["native_pass"] += int(v["native_pass"])
        c["accepted"] += int(r["success"])
        c["written"] += int(r["saved_idx"] is not None)
        reasons.update(v["reasons"])
    for c in groups.values():
        c["missing"] = c["requested"] - c["accepted"]
    return {"by_stratum": dict(groups), "rejections": dict(reasons)}

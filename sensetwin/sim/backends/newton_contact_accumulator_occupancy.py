"""Warp helpers for exact pair occupancy masks and absence bounds."""
from __future__ import annotations

import warp as wp

from .newton_contact_accumulator_geometry import _first_contact_values
from .newton_contact_accumulator_schema import F32, I32, Spatial, V3, Xform


@wp.func
def _set_mask_word(i: int, word: int, bit: int,
                   w0: I32, w1: I32, w2: I32, w3: I32,
                   w4: I32, w5: I32, w6: I32, w7: I32):
    value = 1 << bit
    w0[i] = w0[i] | wp.int32(word == 0) * value
    w1[i] = w1[i] | wp.int32(word == 1) * value
    w2[i] = w2[i] | wp.int32(word == 2) * value
    w3[i] = w3[i] | wp.int32(word == 3) * value
    w4[i] = w4[i] | wp.int32(word == 4) * value
    w5[i] = w5[i] | wp.int32(word == 5) * value
    w6[i] = w6[i] | wp.int32(word == 6) * value
    w7[i] = w7[i] | wp.int32(word == 7) * value


@wp.func
def _finish_occupied(
    i: int, row: int, substep_index: int, dt: float, mask_words: int,
    count: I32, shapes_a: I32, shapes_b: I32,
    points_a: V3, points_b: V3, normals: V3, forces: Spatial,
    shape_body: I32, shape_world: I32, body_q: Xform, body_qd: Spatial,
    out_first_occupied: I32, out_last_occupied: I32, out_occupied: I32,
    out_closing: F32, out_midpoint: V3, out_normal: V3,
    w0: I32, w1: I32, w2: I32, w3: I32,
    w4: I32, w5: I32, w6: I32, w7: I32,
    out_substep_impulse: F32,
):
    if out_last_occupied[i] == substep_index:
        return
    out_last_occupied[i] = substep_index
    out_occupied[i] = out_occupied[i] + 1
    word, bit = substep_index // 32, substep_index % 32
    _set_mask_word(i, word, bit, w0, w1, w2, w3, w4, w5, w6, w7)
    if out_first_occupied[i] >= 0:
        return
    out_first_occupied[i] = substep_index
    closing, midpoint, normal = _first_contact_values(
        row, count, shapes_a, shapes_b, points_a, points_b, normals,
        forces, shape_body, shape_world, body_q, body_qd)
    out_closing[i] = closing
    out_midpoint[i] = midpoint
    out_normal[i] = normal


@wp.func
def _finish_absent(
    i: int, substep_index: int,
    out_last_occupied: I32,
    out_longest_absent: I32,
):
    last = out_last_occupied[i]
    if last < 0:
        return
    if last >= substep_index:
        return
    absent = substep_index - last - 1
    out_longest_absent[i] = max(out_longest_absent[i], absent)

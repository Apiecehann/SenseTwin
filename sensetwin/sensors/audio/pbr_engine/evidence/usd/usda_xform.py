"""USD transform operations and axis tokens."""
from __future__ import annotations

import numpy as np
import re
from ...core.numeric import numeric

from .usda_blocks import _find_bracket_span
from .usda_regex import _DELIM_RE, _NUMBER_RE, _OP_NAME_RE
from .usda_text import _is_ident_char, _mask_usda, numbers


def _extract_xform_ops(masked: str) -> dict[str, str]:
    """Scan all `xformOp:<op> = <scalar | balanced (...)>` assignments in masked USDA text."""
    ops: dict[str, str] = {}
    n = len(masked)
    pos = 0
    prefix = 'xformOp:'
    plen = len(prefix)
    while True:
        idx = masked.find(prefix, pos)
        if idx == -1:
            return ops
        pos = idx + plen
        if idx > 0 and (_is_ident_char(masked[idx - 1]) or masked[idx - 1] == ':'):
            continue
        m_name = _OP_NAME_RE.match(masked, pos)
        if not m_name:
            continue
        op_name = m_name.group(0)
        j = m_name.end()
        while j < n and masked[j].isspace():
            j += 1
        if j >= n or masked[j] != '=':
            continue
        j += 1
        while j < n and masked[j].isspace():
            j += 1
        if j >= n:
            continue
        if masked[j] == '(':
            depth = 0
            k = j
            pat = _DELIM_RE['(']
            end_k = -1
            while k < n:
                dm = pat.search(masked, k)
                if not dm:
                    break
                if dm.group(0) == '(':
                    depth += 1
                else:
                    depth -= 1
                    if depth == 0:
                        end_k = dm.start()
                        break
                k = dm.end()
            if end_k != -1:
                ops[op_name] = masked[j:end_k + 1]
                pos = end_k + 1
        else:
            m_num = _NUMBER_RE.match(masked, j)
            if m_num:
                ops[op_name] = m_num.group(0)
                pos = m_num.end()

def _transform(text, _clean=False, _masked=None):
    masked = _masked if _masked is not None else _mask_usda(text)
    if 'xformOpOrder' not in masked:
        return np.eye(4)
    span = _find_bracket_span(masked, 'xformOpOrder')
    if span is None:
        return np.eye(4)
    order_str = text[span[0]:span[1]]
    ops = _extract_xform_ops(masked)
    names = re.findall(r'"([^"]+)"', order_str)
    result = np.eye(4)
    for name in names:
        invert = name.startswith('!invert!')
        raw_name = name[len('!invert!'):] if invert else name
        if raw_name == '!resetXformStack!':
            continue
        op = raw_name.split('xformOp:')[-1]
        if op not in ops:
            continue
        value = ops[op].strip()
        value = value[:value.rfind(')') + 1] if value.startswith('(') else value.split()[0]
        v = numbers(value)
        kind = op.split(':')[0]
        local = np.eye(4)
        if kind == 'transform' and len(v) == 16:
            local = v.reshape(4, 4).T
        elif kind == 'translate' and len(v) == 3:
            local[:3, 3] = v
        elif kind in ('translateX', 'translateY', 'translateZ') and len(v) >= 1:
            local['XYZ'.index(kind[-1]), 3] = v[0]
        elif kind == 'scale' and len(v) == 3:
            local[:3, :3] = np.diag(v)
        elif kind in ('scaleX', 'scaleY', 'scaleZ') and len(v) >= 1:
            idx = 'XYZ'.index(kind[-1])
            local[idx, idx] = v[0]
        elif kind == 'orient' and len(v) == 4:
            local[:3, :3] = numeric(604, [0], v, 9).reshape(3, 3)
        elif kind.startswith('rotate'):
            axes = kind[6:].lower()
            if axes and all(a in 'xyz' for a in axes):
                angles = [v['xyz'.index(axis)] for axis in axes] if len(v) == 3 else v[0]
                order = ['xyz'.index(a) for a in axes]
                local[:3, :3] = numeric(605, order, angles, 9).reshape(3, 3)
        result = compose(result, local, invert)
    return result

def _read_axis_token(raw: str, masked: str) -> str:
    """Read `axis = "X|Y|Z"` ignoring any occurrences inside strings or comments."""
    n = len(masked)
    pos = 0
    while True:
        idx = masked.find('axis', pos)
        if idx == -1:
            return 'Z'
        pos = idx + 4
        if idx > 0 and (_is_ident_char(masked[idx - 1]) or masked[idx - 1] == ':'):
            continue
        if pos < n and (_is_ident_char(masked[pos]) or masked[pos] == ':'):
            continue
        j = pos
        while j < n and masked[j].isspace():
            j += 1
        if j >= n or masked[j] != '=':
            continue
        j += 1
        while j < n and masked[j].isspace():
            j += 1
        m = re.match(r'["\']([XYZ])["\']', raw[j:j + 4])
        if m:
            return m.group(1)


def compose(parent, local, invert=False):
    data = np.stack((parent, local))
    return numeric(603, [invert], data, 16).reshape(4, 4)

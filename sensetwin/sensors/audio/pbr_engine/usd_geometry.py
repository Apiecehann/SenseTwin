"""Read authored rigid-body properties and transformed bounds of ASCII USD assets."""
from functools import lru_cache
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation


_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_NUMBER_RE = re.compile(_NUMBER)
_USDA_LIT_OR_COMMENT = re.compile(
    r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|@[^@\n]*@|#[^\n]*'
)
_NON_NL = re.compile(r'[^\n]')
_PRIM_DECL = re.compile(r'\b(?:def|over)\s+(?:(\w+)\s+)?"([^"]+)"')
_VSET_DECL = re.compile(r'\bvariantSet\s+"([^"]+)"\s*=')
_BLOCK_TOK = re.compile(r'\(|\[|\b(?:def|over|variantSet)\b')
_DELIM_RE = {
    '{': re.compile(r'[{}]'),
    '(': re.compile(r'[()]'),
    '[': re.compile(r'[\[\]]'),
}
_NUM_TRANS = str.maketrans('(),[]\n\r\t', '        ')
_BAD_NUM_SEQ = re.compile(
    r'[^0-9eE.+\-\s]|(?:\.\d*\.)|(?<![\d])\.(?!\d)|(?<![\d.])[eE]|(?:[eE](?![+-]?\d))|(?:[eE][+-]?\d+[eE])|(?:[+-](?![.\d]))|(?:(?<=[\d.])[+-])'
)
_OP_NAME_RE = re.compile(r'\w+(?::\w+)*')


def _mask_usda(text: str) -> str:
    """Replace USDA string literals (single/double/triple-quoted), @asset@ paths, and # comments
    with spaces while preserving exact character offsets and newlines."""
    if not any(ch in text for ch in ('"', "'", '@', '#')):
        return text
    return _USDA_LIT_OR_COMMENT.sub(lambda m: _NON_NL.sub(' ', m.group(0)), text)


def _strip_comments(text: str) -> str:
    """Remove USD `#` line comments while preserving quoted string literals."""
    if '#' not in text:
        return text
    return _USDA_LIT_OR_COMMENT.sub(lambda m: '' if m.group(0).startswith('#') else m.group(0), text)


def _strip_strings_and_comments(text: str) -> str:
    """Mask USD comments, string literals, and asset paths so literal content cannot spoof syntax."""
    return _mask_usda(text)


def numbers(value):
    if not value or not value.strip():
        return np.empty(0, dtype=np.float64)
    if len(value) > 4096:
        cleaned = value.translate(_NUM_TRANS)
        if not cleaned.strip():
            return np.empty(0, dtype=np.float64)
        if not _BAD_NUM_SEQ.search(cleaned):
            tok_count = len(cleaned.split())
            arr = np.fromstring(cleaned, sep=' ', dtype=np.float64)
            if arr.size == tok_count:
                return arr
    return np.array([float(x) for x in _NUMBER_RE.findall(value)], dtype=np.float64)


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == '_'


def attr(text, name, default=None, _masked=None):
    masked = _masked if _masked is not None else _mask_usda(text)
    if name not in masked:
        return default
    n = len(masked)
    klen = len(name)
    pos = 0
    while True:
        idx = masked.find(name, pos)
        if idx == -1:
            return default
        pos = idx + klen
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
        m = _NUMBER_RE.match(masked, j)
        if m:
            return float(m.group(0))


def _find_bracket_span(masked: str, key: str) -> tuple[int, int] | None:
    """Locate `<key> = [...]` in masked USDA text and return (inner_start, inner_end)."""
    n = len(masked)
    klen = len(key)
    pos = 0
    while True:
        idx = masked.find(key, pos)
        if idx == -1:
            return None
        pos = idx + klen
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
        if j >= n or masked[j] != '[':
            continue
        end = masked.find(']', j + 1)
        if end == -1:
            return None
        return j + 1, end


def _find_bracket_array(text: str, key: str, _masked: str | None = None) -> str | None:
    """Fast C-speed `str.find` extraction of `\\b<key>\\s*=\\s*[...]` immune to strings & comments."""
    masked = _masked if _masked is not None else _mask_usda(text)
    span = _find_bracket_span(masked, key)
    if span is None:
        return None
    return text[span[0]:span[1]]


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
            local[:3, :3] = Rotation.from_quat(v[[1, 2, 3, 0]]).as_matrix()
        elif kind.startswith('rotate'):
            axes = kind[6:].lower()
            if axes and all(a in 'xyz' for a in axes):
                angles = [v['xyz'.index(axis)] for axis in axes] if len(v) == 3 else v[0]
                local[:3, :3] = Rotation.from_euler(axes, angles, degrees=True).as_matrix()
        result = result @ (np.linalg.inv(local) if invert else local)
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


def _points(kind, body, _clean=False, _masked=None):
    masked = _masked if _masked is not None else _mask_usda(body)
    for key in ('points', 'extent'):
        span = _find_bracket_span(masked, key)
        if span is not None:
            raw_arr = masked[span[0]:span[1]]
            if raw_arr.strip():
                pts = numbers(raw_arr).reshape(-1, 3)
                if key == 'points':
                    return pts
                low, high = pts[0], pts[1]
                break
    else:
        if kind == 'Cube':
            half = np.repeat(attr(body, 'size', 2.0, _masked=masked) / 2.0, 3)
        elif kind in ('Sphere', 'Capsule', 'Cylinder', 'Cone'):
            default_r = 0.5 if kind == 'Capsule' else 1.0
            default_h = 1.0 if kind == 'Capsule' else 2.0
            r = attr(body, 'radius', default_r, _masked=masked)
            half = np.repeat(r, 3)
            if kind != 'Sphere':
                ax_char = _read_axis_token(body, masked)
                half['XYZ'.index(ax_char)] = (
                    attr(body, 'height', default_h, _masked=masked) / 2.0 + (r if kind == 'Capsule' else 0.0)
                )
        else:
            return None
        low, high = -half, half
    return np.array(np.meshgrid(*zip(low, high))).reshape(3, -1).T


def _primitive_world_bounds(kind, body, xf, unit, _clean=False, _masked=None):
    """Compute exact world-space (lo, hi) bounds and analytic primitive metadata."""
    masked = _masked if _masked is not None else _mask_usda(body)
    meta = {}
    if kind == 'Sphere':
        r = attr(body, 'radius', None, _masked=masked)
        if r is None:
            span = _find_bracket_span(masked, 'extent')
            if span is not None and masked[span[0]:span[1]].strip():
                pts = numbers(masked[span[0]:span[1]]).reshape(-1, 3)
                r = float(np.max(pts[1] - pts[0]) / 2.0)
            else:
                r = 1.0
        lin = xf[:3, :3]
        center = unit * xf[:3, 3]
        half = unit * r * np.linalg.norm(lin, axis=1)
        det_abs = abs(float(np.linalg.det(lin)))
        r_eq = float(unit * r * (det_abs ** (1.0 / 3.0)))
        meta['primitive_kind'] = 'Sphere'
        meta['primitive_radius_m'] = r_eq
        meta['primitive_volume_m3'] = float((4.0 / 3.0) * math.pi * ((unit * r) ** 3) * det_abs)
        meta['primitive_base_radius_m'] = float(unit * r)
        meta['primitive_lin'] = tuple(float(v) for v in lin.ravel())
        return center - half, center + half, meta
    if kind in ('Cylinder', 'Capsule', 'Cone'):
        default_r = 0.5 if kind == 'Capsule' else 1.0
        default_h = 1.0 if kind == 'Capsule' else 2.0
        r = attr(body, 'radius', default_r, _masked=masked)
        h = attr(body, 'height', default_h, _masked=masked)
        ax_char = _read_axis_token(body, masked)
        ax_idx = 'XYZ'.index(ax_char)
        lin = xf[:3, :3]
        col_norms = np.linalg.norm(lin, axis=0)
        radial_idx = [i for i in range(3) if i != ax_idx]
        r0 = float(unit * r * col_norms[radial_idx[0]])
        r1 = float(unit * r * col_norms[radial_idx[1]])
        h_cyl = float(unit * h * col_norms[ax_idx])
        h_tot = float(unit * (h + (2.0 * r if kind == 'Capsule' else 0.0)) * col_norms[ax_idx])
        det_abs = abs(float(np.linalg.det(lin)))
        if kind == 'Cylinder':
            local_vol = math.pi * (r ** 2) * h
        elif kind == 'Cone':
            local_vol = (math.pi / 3.0) * (r ** 2) * h
        else:
            local_vol = math.pi * (r ** 2) * h + (4.0 / 3.0) * math.pi * (r ** 3)
        meta['primitive_kind'] = kind
        meta['primitive_axis'] = ax_char
        meta['primitive_radius_m'] = float(math.sqrt(r0 * r1))
        meta['primitive_height_m'] = h_tot
        meta['primitive_volume_m3'] = float(local_vol * (unit ** 3) * det_abs)
        meta['primitive_base_radius_m'] = float(unit * r)
        meta['primitive_base_height_m'] = float(unit * h)
        meta['primitive_lin'] = tuple(float(v) for v in lin.ravel())
        meta['primitive_axis_vec'] = tuple(float(v) for v in lin[:, ax_idx])
        meta['primitive_rad_vecs'] = (
            tuple(float(v) for v in lin[:, radial_idx[0]]),
            tuple(float(v) for v in lin[:, radial_idx[1]]),
        )
        # Exact transformed world AABB via analytic support function (rotation-, shear-, and scale-exact).
        center = unit * xf[:3, 3]
        a_par = lin[:, ax_idx]
        a_perp = np.hypot(lin[:, radial_idx[0]], lin[:, radial_idx[1]])
        if kind == 'Cylinder':
            half = unit * (0.5 * h * np.abs(a_par) + r * a_perp)
            return center - half, center + half, meta
        if kind == 'Capsule':
            half = unit * (0.5 * h * np.abs(a_par) + r * np.linalg.norm(lin, axis=1))
            return center - half, center + half, meta
        # Cone: base disk centered at -h/2*u, apex at +h/2*u.
        apex = center + unit * 0.5 * h * a_par
        base_c = center - unit * 0.5 * h * a_par
        lo = np.minimum(apex, base_c - unit * r * a_perp)
        hi = np.maximum(apex, base_c + unit * r * a_perp)
        return lo, hi, meta
    pts = _points(kind, body, _clean=True, _masked=masked)
    if pts is None or not len(pts):
        return None, None, meta
    world = unit * (pts @ xf[:3, :3].T + xf[:3, 3])
    return world.min(axis=0), world.max(axis=0), meta


def _parse_variant_selections(header: str) -> dict[str, str]:
    selections: dict[str, str] = {}
    m = re.search(r'\bvariants\s*=\s*\{([^{}]*)\}', header)
    if not m:
        return selections
    for vm in re.finditer(r'\bstring\s+(\w+)\s*=\s*"([^"]+)"', m[1]):
        selections[vm[1]] = vm[2]
    return selections


def _parse_usda_tree(text: str, _clean: bool = False, _masked: str | None = None) -> list[dict]:
    """Parse USDA prim hierarchy at C-regex speed using a single quote/asset/comment-masked scanner."""
    masked = _masked if _masked is not None else _mask_usda(text)
    n = len(masked)
    nodes: list[dict] = []

    def _match_delim(i: int, open_ch: str, close_ch: str) -> int:
        pat = _DELIM_RE[open_ch]
        depth = 0
        pos = i
        while pos < n:
            m = pat.search(masked, pos)
            if not m:
                return n - 1
            if m.group(0) == open_ch:
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return m.start()
            pos = m.end()
        return n - 1

    def _skip_ws(i: int) -> int:
        while i < n and masked[i].isspace():
            i += 1
        return i

    def _parse_block(start: int, end: int, parent: dict | None, active_variants: dict[str, str]):
        i = start
        own_parts: list[tuple[str, str]] = []
        chunk_start = start
        while i < end:
            m_tok = _BLOCK_TOK.search(masked, i, end)
            if not m_tok:
                break
            i = m_tok.start()
            tok = m_tok.group(0)
            if tok == '[':
                i = _match_delim(i, '[', ']') + 1
                continue
            if tok == '(':
                i = _match_delim(i, '(', ')') + 1
                continue
            if tok in ('def', 'over'):
                m_prim = _PRIM_DECL.match(text, i)
                if m_prim and (i == start or not _is_ident_char(masked[i - 1])):
                    own_parts.append((text[chunk_start:i], masked[chunk_start:i]))
                    kind = m_prim[1] or ''
                    name = m_prim[2]
                    pos = _skip_ws(m_prim.end())
                    header = ''
                    header_masked = ''
                    if pos < end and masked[pos] == '(':
                        h_end = _match_delim(pos, '(', ')')
                        header = text[pos + 1:h_end]
                        header_masked = masked[pos + 1:h_end]
                        pos = _skip_ws(h_end + 1)
                    if pos < end and masked[pos] == '{':
                        b_end = _match_delim(pos, '{', '}')
                        # Evaluate `active = false` on masked header so string docs cannot spoof it!
                        is_inactive = bool(re.search(r'\bactive\s*=\s*(?:false|0)\b', header_masked, re.I))
                        if not is_inactive:
                            own_variants = _parse_variant_selections(header)
                            node = {
                                'kind': kind,
                                'name': name,
                                'parent': parent,
                                'header': header,
                                'parts': [],
                                'masked_parts': [],
                            }
                            nodes.append(node)
                            sub_parts = _parse_block(pos + 1, b_end, node, own_variants)
                            node['parts'] = [p[0] for p in sub_parts]
                            node['masked_parts'] = [p[1] for p in sub_parts]
                        i = b_end + 1
                        chunk_start = i
                        continue
            elif tok == 'variantSet':
                m_vset = _VSET_DECL.match(text, i)
                if m_vset and (i == start or not _is_ident_char(masked[i - 1])):
                    own_parts.append((text[chunk_start:i], masked[chunk_start:i]))
                    vset_name = m_vset[1]
                    pos = _skip_ws(m_vset.end())
                    if pos < end and masked[pos] == '{':
                        vs_end = _match_delim(pos, '{', '}')
                        selected = active_variants.get(vset_name)
                        vi = pos + 1
                        while vi < vs_end:
                            while vi < vs_end and text[vi].isspace():
                                vi += 1
                            if vi < vs_end and text[vi] == '"':
                                m_vn = re.match(r'"((?:\\.|[^"\\])*)"', text[vi:vs_end])
                                if m_vn:
                                    vname = m_vn.group(1)
                                    vp = _skip_ws(vi + m_vn.end())
                                    if vp < vs_end and masked[vp] == '(':
                                        vp = _skip_ws(_match_delim(vp, '(', ')') + 1)
                                    if vp < vs_end and masked[vp] == '{':
                                        vb_end = _match_delim(vp, '{', '}')
                                        if selected is not None and vname == selected:
                                            own_parts.extend(_parse_block(vp + 1, vb_end, parent, active_variants))
                                        vi = vb_end + 1
                                        continue
                            vi += 1
                        i = vs_end + 1
                        chunk_start = i
                        continue
            i = m_tok.end()
        own_parts.append((text[chunk_start:end], masked[chunk_start:end]))
        return own_parts

    _parse_block(0, n, None, {})
    return nodes


def component_geometry(name, dims):
    """Identify functional submeshes independently of their enclosing asset path."""
    name = name.casefold()
    if min(dims) <= 0:
        return {}
    if 'hinge_pin' in name or 'hinge_axle' in name:
        return {'journal_dims_m': tuple(dims)}
    if 'clear_rear_panel' in name or 'transparent_side_opening_door' in name:
        return {'panel_dims_m': tuple(dims)}
    if 'compression_spring' in name or 'leaf_spring' in name:
        return {'spring_dims_m': tuple(dims)}
    if any(token in name for token in ('ruler_blade', 'ruler_strip', 'cantilever_beam')):
        return {'beam_dims_m': tuple(dims)}
    if 'stationary_rail' in name:
        return {'runner_dims_m': tuple(dims)}
    if 'shaft' in name and max(dims) > 3 * min(dims):
        return {'shaft_dims_m': tuple(dims)}
    if 'slide_edge' in name and dims[2] > min(dims[:2]):
        return {'track_dims_m': tuple(dims)}
    return {}


def read_asset(path, prim_name=None):
    path = Path(path)
    stat = path.stat()
    return dict(_read(path.resolve(), stat.st_mtime_ns, stat.st_size, prim_name))


@lru_cache(maxsize=128)
def _read(path, mtime, size, prim_name=None):
    with path.open('rb') as stream:
        ascii_layer = stream.read(5) == b'#usda'
        if ascii_layer:
            text = stream.read().decode('utf8')
    if not ascii_layer:
        try:
            from pxr import Sdf
        except ImportError:
            return {'basis': 'binary_usd'}
        layer = Sdf.Layer.OpenAsAnonymous(str(path))
        if not layer:
            return {'basis': 'unreadable_usd'}
        text = layer.ExportToString()

    masked_full = _mask_usda(text)
    unit = attr(text, 'metersPerUnit', 0.01, _masked=masked_full)
    kg = attr(text, 'kilogramsPerUnit', 1.0, _masked=masked_full)
    nodes = _parse_usda_tree(text, _masked=masked_full)

    # First compute transforms for every active node.
    for node in nodes:
        body = '\n'.join(node['parts'])
        body_masked = '\n'.join(node['masked_parts'])
        node['body'] = body
        node['body_masked'] = body_masked
        parent = node['parent']
        node['path'] = (parent['path'] if parent else '') + '/' + node['name']
        xf = _transform(body, _masked=body_masked)
        if parent and '!resetXformStack!' not in body:
            xf = parent['xf'] @ xf
        node['xf'] = xf

    # Optional prim-subtree scoping when caller targets a specific prim.
    if prim_name:
        target_nodes = set()
        for node in nodes:
            if node['name'] == prim_name:
                target_nodes.add(id(node))
            elif node['parent'] is not None and id(node['parent']) in target_nodes:
                target_nodes.add(id(node))
        scoped_nodes = [node for node in nodes if id(node) in target_nodes]
    else:
        scoped_nodes = nodes

    # Track independent rigid-body mass scopes (parent overrides don't double-count).
    mass_scopes: list[tuple[dict, float]] = []

    def _has_ancestor(node: dict, anc_ids: set[int]) -> bool:
        cur = node['parent']
        while cur is not None:
            if id(cur) in anc_ids:
                return True
            cur = cur['parent']
        return False

    bounds, declared_materials, bound_materials, properties, shapes = [], [], [], {}, []
    bound_parts: list[dict] = []
    prim_metas: list[dict] = []

    joint_links = {}
    hinge_links = set()
    for node in scoped_nodes:
        body = node['body']
        body_masked = node['body_masked']
        xf = node['xf']

        if node['kind'] == 'PhysicsRevoluteJoint':
            child = re.search(r'rel\s+physics:body1\s*=\s*<([^>]+)>', body_masked)
            if child:
                hinge_links.add(child[1].rstrip('/'))
        if node['kind'] == 'PhysicsPrismaticJoint':
            child = re.search(r'rel\s+physics:body1\s*=\s*<([^>]+)>', body_masked)
            if child:
                joint_links[node['name']] = child[1].rstrip('/')
            limits = [attr(body, 'physics:'+key, None, _masked=body_masked)
                      for key in ('lowerLimit', 'upperLimit')]
            if all(v is not None for v in limits) and limits[0] < limits[1]:
                properties.setdefault('joint_limits_m', tuple(v*unit for v in limits))
        if node['kind'] == 'PhysicsPrismaticJoint' and 'bend' in node['name'].lower():
            m_dt = re.search(r'\bdrive:linear:physics:type\s*=', body_masked, re.I)
            drive_type = 'force'
            if m_dt:
                j_dt = m_dt.end()
                while j_dt < len(body) and body[j_dt].isspace():
                    j_dt += 1
                m_val = re.match(r'"([^"]+)"', body[j_dt:j_dt + 40])
                if m_val:
                    drive_type = m_val[1].lower()
            stiffness = attr(body, 'drive:linear:physics:stiffness', _masked=body_masked)
            damping = attr(body, 'drive:linear:physics:damping', _masked=body_masked)
            if drive_type == 'acceleration':
                if stiffness is not None and stiffness > 0:
                    properties['beam_accel_stiffness_s2'] = stiffness
                if damping is not None:
                    properties['beam_accel_damping_s1'] = damping
            else:
                if stiffness is not None and stiffness > 0:
                    properties['beam_stiffness_n_m'] = stiffness * kg
                if damping is not None:
                    properties['beam_damping_ns_m'] = damping * kg

        if node['kind'] == 'Material':
            declared_materials.append(node['name'])

        bind_m = re.search(r'\brel\s+material:binding\s*=\s*<([^>]+)>', body_masked) if 'material:binding' in body_masked else None
        bound_mat = bind_m[1].rstrip('/').split('/')[-1] if bind_m else None
        if bound_mat and bound_mat not in bound_materials:
            bound_materials.append(bound_mat)

        val_mass = attr(body, 'physics:mass', _masked=body_masked)
        if val_mass is not None and val_mass > 0:
            mass_scopes.append((node, val_mass * kg))

        val_dens = attr(body, 'physics:density', _masked=body_masked)
        if val_dens is not None and val_dens > 0:
            properties.setdefault('density_kg_m3', val_dens * (kg / unit ** 3))

        kin = re.search(r'\bphysics:kinematicEnabled\s*=\s*(true|false|1|0)\b', body_masked, re.I) if 'physics:kinematicEnabled' in body_masked else None
        if kin:
            properties.setdefault('kinematic', kin[1].lower() in ('true', '1'))

        enabled = re.search(r'\bphysics:rigidBodyEnabled\s*=\s*(true|false|1|0)\b', body_masked, re.I) if 'physics:rigidBodyEnabled' in body_masked else None
        if enabled:
            properties.setdefault('static', enabled[1].lower() in ('false', '0'))

        inertia = re.search(r'\bphysics:diagonalInertia\s*=\s*\(([^)]+)\)', body_masked) if 'physics:diagonalInertia' in body_masked else None
        if inertia:
            properties.setdefault('inertia_kg_m2', tuple(numbers(inertia[1]) * kg * unit ** 2))

        if node['kind'] not in ('Mesh', 'Cube', 'Sphere', 'Capsule', 'Cylinder', 'Cone'):
            continue

        lo, hi, pmeta = _primitive_world_bounds(node['kind'], body, xf, unit, _masked=body_masked)
        if lo is not None and hi is not None:
            bounds.extend((lo, hi))
            shapes.append(node['kind'])
            if pmeta:
                prim_metas.append(pmeta)
            dims = hi - lo
            if 'bristle' in node['name'].lower():
                properties['bristle_count'] = properties.get('bristle_count', 0) + 1
            if bound_mat:
                bound_parts.append({
                    'name': node['name'],
                    'material': bound_mat,
                    'path': node['path'],
                    'bounds_m': (tuple(lo), tuple(hi)),
                    'dims_m': tuple(dims),
                })
            for key, value in component_geometry(node['name'], dims).items():
                properties.setdefault(key, value)
            if node['name'].lower().startswith('rail_'):
                properties.setdefault('rail_bounds_m', []).append((tuple(lo), tuple(hi)))
            if node['name'].lower() in {'floor', 'base', 'bottom'}:
                if 0 < dims[2] < min(dims[:2]):
                    properties.setdefault('floor_dims_m', tuple(dims))

    # Reconcile mass across independent rigid-body scopes without silently dropping siblings.
    if mass_scopes:
        scope_ids = {id(n) for n, _ in mass_scopes}
        top_masses = [(n, m) for n, m in mass_scopes if not _has_ancestor(n, scope_ids)]
        if len(top_masses) == 1:
            properties['mass_kg'] = top_masses[0][1]
        else:
            properties['mass_kg'] = sum(m for _, m in top_masses)
            properties['rigid_body_masses_kg'] = {n['name']: m for n, m in top_masses}
            properties['multi_rigid_body'] = True

    if joint_links:
        by_path = {node['path']: mass for node, mass in mass_scopes}
        properties['joint_links'] = {}
        for joint, path in joint_links.items():
            if path not in by_path:
                continue
            link = {'mass_kg': by_path[path]}
            boxes = [part['bounds_m'] for part in bound_parts if part['path'].startswith(path + '/')]
            if boxes:
                link['dims_m'] = tuple(np.max(np.asarray(boxes)[:, 1], axis=0)
                                       - np.min(np.asarray(boxes)[:, 0], axis=0))
            properties['joint_links'][joint] = link

    if 'rail_bounds_m' in properties:
        properties['rail_bounds_m'] = tuple(properties['rail_bounds_m'])

    if bounds:
        arr = np.asarray(bounds, dtype=np.float64)
        properties['dims_m'] = tuple(arr.max(axis=0) - arr.min(axis=0))
        properties['bounds_m'] = (tuple(arr.min(axis=0)), tuple(arr.max(axis=0)))

    if len(shapes) == 1 and len(prim_metas) == 1:
        properties.update(prim_metas[0])

    if hinge_links:
        for part in bound_parts:
            part['on_hinge_link'] = any(part['path'].startswith(link + '/') for link in hinge_links)
    if bound_parts:
        properties['bound_parts'] = tuple(bound_parts)

    materials = tuple(bound_materials) if bound_materials else tuple(declared_materials)
    return dict(
        properties,
        basis='usda' if ascii_layer else 'usd',
        materials=materials,
        primitives=tuple(shapes),
    )

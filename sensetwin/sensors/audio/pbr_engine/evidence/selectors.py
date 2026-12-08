"""Body selector matching and contact parameters."""
from __future__ import annotations

import math
from fnmatch import fnmatchcase

from .numbers import _is_finite_number


_PRIMARY = ('specimen', 'block', 'peg', 'bulb', 'drawer', 'hinge', 'plug', 'button', 'mechanism', 'tool', 'knife')

_SECONDARY = ('support', 'socket', 'fixture', 'board', 'guide_left', 'table')

def contact_pair_names(bodies):
    primary = next((k for k in _PRIMARY if k in bodies), None)
    # Prefer an explicit mating socket/receiver prim (e.g., TightSocket on key "mechanism") over a generic fixture.
    secondary = None
    for k, info in bodies.items():
        if k == primary:
            continue
        prim_l = str(info.get('prim', '')).lower()
        if k == 'socket' or 'socket' in prim_l or 'receiver' in prim_l:
            secondary = k
            break
    if secondary is None and 'table' in bodies and {'guide_left', 'guide_right'} & bodies.keys() and 'support' not in bodies:
        secondary = 'table'
    if secondary is None:
        secondary = next((k for k in _SECONDARY if k in bodies and k != primary), None)
    return (primary, secondary)

def _prefix_compatible(prefix_segs, body):
    """Verify selector segments preceding the body name are wildcard or match the body's prim_path."""
    if not prefix_segs:
        return True
    prim_path = str(body.get('prim_path') or '').strip('/').lower()
    path_segs = [s for s in prim_path.split('/') if s][:-1] if '/' in prim_path else []
    non_wild = [s for s in prefix_segs if s != '*']
    if not non_wild:
        return True
    if not path_segs:
        return False
    # Check ordered wildcard match against known parent path segments.
    return fnmatchcase('/'.join(path_segs), '/'.join(prefix_segs))

def _classify_body_selectors(entries, name, bodies):
    """Partition contact selectors into whole-body matches vs direct child-collider matches."""
    body = bodies[name]
    prim = body['prim'].lower()
    cands = (prim, name.lower(), 'audio' + name.lower(), 'push' + name.lower())
    body_matches = []
    child_matches = []
    for selector, props in entries.items():
        if not isinstance(props, dict):
            continue
        raw_segs = [tok for tok in selector.strip('/').split('/') if tok]
        segs = [tok.lower() for tok in raw_segs]
        if not segs:
            continue
        # Body-wide: terminal segment matches body (e.g. */AudioSupport, */Audio*, */Fracture*),
        # OR penultimate segment matches body with trailing wildcard (e.g. */AudioSupport/*).
        # Child-collider: direct child (*/Body/Child) or nested child subtree (*/Body/Child/* or */Body/*/*).
        if segs[-1] != '*' and any(fnmatchcase(c, segs[-1]) for c in cands) and _prefix_compatible(segs[:-1], body):
            body_matches.append((selector, props))
        elif (len(segs) >= 2 and segs[-1] == '*' and segs[-2] != '*'
              and any(fnmatchcase(c, segs[-2]) for c in cands) and _prefix_compatible(segs[:-2], body)):
            body_matches.append((selector, props))
        elif (len(segs) >= 2 and segs[-1] != '*' and segs[-2] != '*'
              and any(fnmatchcase(c, segs[-2]) for c in cands) and _prefix_compatible(segs[:-2], body)):
            child_matches.append((raw_segs[-1], selector, props))
        elif (len(segs) >= 3 and segs[-1] == '*' and segs[-3] != '*'
              and any(fnmatchcase(c, segs[-3]) for c in cands) and _prefix_compatible(segs[:-3], body)):
            child_matches.append((raw_segs[-2], selector, props))
    body_matches.sort(key=lambda item: (item[0].endswith('/*'), -item[1].get('priority', 0), item[0]))
    child_matches.sort(key=lambda item: (-item[2].get('priority', 0), item[1]))
    return body_matches, child_matches

def contact_parameters(entries, names, bodies, *, receiver_children=()):
    """Select receiver surface properties, filling missing fields from the tool.
    Body-wide selectors take precedence over unqualified child-collider selectors;
    child values are used when unanimous across child colliders of that body.
    """
    result = {}
    for name in reversed(names):
        if not name or name not in bodies:
            continue
        body_matches, child_matches = _classify_body_selectors(entries, name, bodies)
        if name == names[-1] and receiver_children:
            selected = [item for item in child_matches if item[0].lower() in receiver_children]
            if selected:
                child_matches = selected
        for prop, field in [('kd', 'contact_kd'), ('mu', 'contact_mu'), ('mu_rolling', 'rolling_friction_m')]:
            if field in result:
                continue
            b_vals = [float(props[prop]) for _, props in body_matches if _is_finite_number(props.get(prop))]
            if b_vals:
                result[field] = b_vals[0]
                continue
            c_vals = [float(props[prop]) for _, _, props in child_matches if _is_finite_number(props.get(prop))]
            if c_vals and all(math.isclose(v, c_vals[0], rel_tol=1e-9, abs_tol=1e-12) for v in c_vals):
                result[field] = c_vals[0]
    return result

"""Continuous passivity of attested, compressively loaded shape pairs."""

from dataclasses import replace
from math import fsum, inf, nextafter

from .stalled_translation import allowance


class Prescribed:
    """Render origin for a measured constant-wrench response."""

    face_changes = ()
    reduced = frozenset()


def measured(trial, result, state, binding):
    if isinstance(result, Prescribed):
        # Any caller replacement must lose the native origin.
        trial = replace(trial)
        origin = state, binding, result.face_changes, result.reduced
        object.__setattr__(trial, "_reference", origin)
    return trial


def _unchanged(trial, state, binding):
    expected = (state, binding)
    return all(a is b for a, b in zip(expected, trial._reference[:2],
                                      strict=True))


def _fixed(trial, state, binding):
    if not trial._reference:
        return False
    return _unchanged(trial, state, binding) and not any(
        any(c.direct_air_j) for _, c in trial.contacts)


def carry(opening, state, binding, trial, coupled, checks):
    data = binding.contact_points()
    stored = dict(state.compression)
    stored.update((k, c.compression_j) for k, c in trial.contacts
                  if c.compression_j)
    fixed = _fixed(trial, state, binding)
    _face_limits(checks, trial, fixed, binding.clock[trial.substep_index])
    reduced = _reduced(trial, fixed)
    remaining = []
    for key, solve in coupled.items():
        if key in stored or not _loaded(data, solve):
            continue
        amount = _charge(checks, solve, opening.get(key, 0.), fixed,
                         key in reduced)
        remaining.append((key, _local(
            checks, key, amount, data, solve, trial)))
    return tuple(remaining)


def _reduced(trial, fixed):
    return trial._reference[3] if fixed else ()


def _face_limits(checks, trial, fixed, step):
    if not fixed:
        return
    _apply_faces(checks, trial, step)


def _apply_faces(checks, trial, step):
    for face, delta in zip(step.faces, trial._reference[2], strict=True):
        if face.solve.interaction in trial._reference[3]:
            continue
        key = face.solve.interaction, "friction"
        cap = checks[key]
        checks[key] = cap._replace(local_j=max(cap.local_j, delta))


def _local(checks, key, amount, data, solve, trial):
    if amount >= 0.:
        return amount
    limit = allowance(data, solve, trial)
    joint = checks[key, "joint"]
    checks[key, "joint"] = joint._replace(local_j=limit)
    return 0. if -amount <= limit else amount


def _loaded(data, solve):
    force = data.get("force_on_body0_world_n")
    normal = data.get("normal_a_to_b")
    if force is None or normal is None:
        return False
    return any(_compressed(force, normal, p.ordinal) for p in solve.points)


def _compressed(force, normal, index):
    rows = zip(force[index], normal[index], strict=True)
    return fsum(float(f) * float(n) for f, n in rows) < 0.


def _charge(checks, solve, prior, fixed, reduced):
    key = solve.interaction
    if not 0. <= prior < inf:
        raise ValueError("invalid opening pair balance")
    joint = checks[key, "joint"]
    _current_limits(checks, solve, prior, fixed and not reduced)
    if fixed:
        _paired_caps(checks, key)
    terms = (*joint.signed, -prior)
    checks[key, "joint"] = joint._replace(signed=terms)
    return _remainder(terms)


def _paired_caps(checks, key):
    # Keep the individual terms for a single accurate sum with rigid work.
    for name in ("normal", "friction"):
        cap = checks[key, name]
        checks[key, name] = cap._replace(
            signed=cap.signed + cap.positive, positive=())


def _remainder(terms):
    amount = -fsum(terms)
    # Round the saved balance toward zero if nearest inflated it.
    if fsum((*terms, amount)) > 0.:
        return nextafter(amount, 0.)
    return amount


def _current_limits(checks, solve, prior, fixed):
    if not prior:
        return
    key = solve.interaction
    normal = fsum(p.signed_work_j[0] for p in solve.points)
    if fixed and normal > 0.:
        # The signed prefix still charges the measured normal response.
        cap = checks[key, "normal"]
        checks[key, "normal"] = cap._replace(positive=())
        return
    _limit_additions(checks, key, checks[key, "joint"])


def _limit_additions(checks, key, joint):
    additions = []
    for name in ("normal", "friction"):
        cap = checks[key, name]
        additions.extend(cap.positive)
        additions.extend(cap.signed[1:])
    checks[key, "current joint"] = joint._replace(
        additions=tuple(additions))

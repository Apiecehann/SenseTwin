"""Sturm isolation on the actual binary polynomial, including even roots."""

from fractions import Fraction
from itertools import pairwise

import numpy as np


def _trim(values):
    while values and not values[-1]:
        values.pop()
    return values


def _evaluate(values, x):
    y = 0
    for v in reversed(values):
        y = y*x + v
    return y


def _remainder(a, b):
    r = a.copy()
    while len(r) >= len(b):
        scale = r[-1] / b[-1]
        start = len(r) - len(b)
        for i, value in enumerate(b):
            r[start+i] -= value*scale
        _trim(r)
    return [-v for v in r]


def _chain(values):
    if len(values) < 2:
        return [values]
    derivative = [i*v for i, v in enumerate(values)][1:]
    rows = [values, derivative]
    while r := _remainder(*rows[-2:]):
        rows.append(r)
    return rows


def _variation(chain, x):
    values = [_evaluate(row, x) for row in chain]
    signs = list(filter(bool, values))
    return sum(a*b < 0 for a, b in pairwise(signs))


def _split(poly, a, b):
    # Never evaluate a Sturm count at a multiple root.
    for i in range(2, len(poly)+3):
        x = a+(b-a)/i
        if _evaluate(poly, x):
            return x
    raise ArithmeticError("indeterminate polynomial")


def _bisect(chain):
    a, b = Fraction(0), Fraction(1)
    pending = [(a, b, _variation(chain, a), _variation(chain, b))]
    while pending:
        a, b, left, right = pending.pop()
        if left != right:
            yield from _narrow(chain, pending, a, b, left, right)


def _narrow(chain, pending, a, b, left, right):
    if (b-a).denominator.bit_length() > 2048:
        raise ArithmeticError("unresolved polynomial root rounding")
    if float(a) == float(b):
        yield _isolated(a, left-right)
        return
    x = _split(chain[0], a, b)
    middle = _variation(chain, x)
    pending.extend(((x, b, middle, right), (a, x, left, middle)))


def _isolated(a, count):
    if count != 1:
        raise ArithmeticError("unresolved event cluster")
    return float(a)


def _interior(poly):
    while poly and not poly[0]:
        poly.pop(0)
    while poly and sum(poly) == 0:
        poly = list(np.cumsum(poly[:-1], dtype=object))
    return poly


def roots(coef):
    """Distinct interior roots rounded to binary64 in increasing order."""
    poly = _interior(_trim([Fraction(float(v)) for v in coef]))
    if len(poly) < 2:
        return ()
    if len(poly) == 2:
        return _linear(-poly[0]/poly[1])
    result = tuple(_bisect(_chain(poly)))
    return _check(result)


def _linear(x):
    return _check((float(x),)) if 0 < x < 1 else ()


def _check(result):
    if not all(0 < x < 1 for x in result):
        raise ArithmeticError("unresolved endpoint event")
    if len(set(result)) != len(result):
        raise ArithmeticError("indistinguishable events")
    return result

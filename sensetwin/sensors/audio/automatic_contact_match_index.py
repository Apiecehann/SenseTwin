"""Dynamic interval and signature indexes for automatic-contact matching."""
from __future__ import annotations

from itertools import product
import math

_NORMAL_BUCKET = 1.0e-6
_INFINITY = float("inf")


class ContactMatchIndex:
    """Match overlaps while removing each automatic record at most once."""

    def __init__(self, records):
        self.records = tuple(records)
        self._pairs = {}
        self._signatures = {}
        self._keys = {}
        self.query_steps = 0
        for index, record in enumerate(self.records):
            self._add(index, record)

    def match(self, record, decision):
        """Return duplicates and the first remaining overlapping conflict."""
        duplicates = []
        ignored = set()
        while True:
            candidate = self._collect_duplicate(
                record, decision, ignored)
            if candidate is None:
                break
            duplicates.append(candidate)
        return duplicates, self._conflict(record)

    def unmatched(self):
        return tuple(record for index, record in enumerate(self.records)
                     if index in self._keys)

    def _add(self, index, record):
        pair = _pair_key(record)
        signature = _signature_key(record, _normal_bucket(record.normal))
        self._pairs.setdefault(pair, _IntervalTreap())
        self._signatures.setdefault(signature, _IntervalTreap())
        self._keys[index] = []
        for span in record.intervals:
            start = record.time_s + span.start_s
            key = self._pairs[pair].add(start, start + span.duration_s, index)
            self._signatures[signature].add(start, start + span.duration_s,
                                            index, key=key)
            self._keys[index].append((pair, signature, key))

    def _collect_duplicate(self, record, decision, ignored):
        position = self._next_signature(record, ignored)
        if position is None:
            return None
        candidate = self.records[position]
        if decision(record, candidate) != "duplicate":
            ignored.add(position)
            return None
        self._remove(position)
        return candidate

    def _next_signature(self, record, ignored):
        found = None
        start, stop = _record_span(record)
        for bucket in _normal_buckets(record.normal):
            position = _signature_position(
                self, record, bucket, start, stop, ignored)
            found = _choose_position(found, position)
        return found

    def _remove(self, index):
        for pair, signature, key in self._keys.pop(index):
            self._pairs[pair].remove(key)
            self._signatures[signature].remove(key)

    def _conflict(self, record):
        tree = self._pairs.get(_pair_key(record))
        if tree is None:
            return None
        start, stop = _record_span(record)
        position = tree.query(start, stop, set(), self)
        return None if position is None else self.records[position]


class _IntervalTreap:
    """Expected-logarithmic overlap and deletion over active intervals."""

    def __init__(self):
        self.root = None
        self._serial = 0
        self._state = 1

    def add(self, start, stop, index, *, key=None):
        self._serial += 1
        key = key or (start, stop, index, self._serial)
        self._state = (1664525 * self._state + 1013904223) & 0xFFFFFFFF
        node = _Node(key, start, stop, index, self._state)
        self.root = _insert(self.root, node)
        return key

    def remove(self, key):
        self.root = _remove(self.root, key)

    def query(self, start, stop, excluded, owner):
        value = _query(self.root, start, stop, excluded, owner, _INFINITY)
        return None if math.isinf(value) else value


class _Node:
    __slots__ = ("key", "start", "stop", "index", "priority", "left", "right",
                 "min_start", "max_stop", "min_index")

    def __init__(self, key, start, stop, index, priority):
        self.key = key
        self.start = start
        self.stop = stop
        self.index = index
        self.priority = priority
        self.left = None
        self.right = None
        self.min_start = start
        self.max_stop = stop
        self.min_index = index


def _insert(root, node):
    if root is None:
        return node
    if node.priority < root.priority:
        left, right = _split(root, node.key)
        node.left, node.right = left, right
        _pull(node)
        return node
    return _insert_below(root, node)


def _insert_below(root, node):
    if node.key < root.key:
        root.left = _insert(root.left, node)
    else:
        root.right = _insert(root.right, node)
    _pull(root)
    return root


def _split(root, key):
    if root is None:
        return None, None
    if root.key < key:
        root.right, right = _split(root.right, key)
        _pull(root)
        return root, right
    left, root.left = _split(root.left, key)
    _pull(root)
    return left, root


def _remove(root, key):
    if root is None:
        return None
    if key == root.key:
        return _merge(root.left, root.right)
    return _remove_below(root, key)


def _remove_below(root, key):
    if key < root.key:
        root.left = _remove(root.left, key)
    else:
        root.right = _remove(root.right, key)
    _pull(root)
    return root


def _merge(left, right):
    if left is None:
        return right
    if right is None:
        return left
    return _merge_roots(left, right)


def _merge_roots(left, right):
    if left.priority < right.priority:
        left.right = _merge(left.right, right)
        _pull(left)
        return left
    right.left = _merge(left, right.left)
    _pull(right)
    return right


def _pull(node):
    node.min_start = _minimum(node.start, node.left, node.right, "min_start")
    node.max_stop = _maximum(node.stop, node.left, node.right, "max_stop")
    node.min_index = _minimum(node.index, node.left, node.right, "min_index")


def _minimum(value, left, right, name):
    for node in (left, right):
        if node is not None:
            value = min(value, getattr(node, name))
    return value


def _maximum(value, left, right, name):
    for node in (left, right):
        if node is not None:
            value = max(value, getattr(node, name))
    return value


def _query(node, start, stop, excluded, owner, best):
    if not _queryable(node, start, stop, best):
        return best
    owner.query_steps += 1
    best = _query(node.left, start, stop, excluded, owner, best)
    if _node_overlaps(node, start, stop, excluded):
        best = min(best, node.index)
    return _query(node.right, start, stop, excluded, owner, best)


def _queryable(node, start, stop, best):
    if node is None:
        return False
    if node.min_start >= stop or node.max_stop <= start:
        return False
    return node.min_index < best


def _node_overlaps(node, start, stop, excluded):
    if node.index in excluded:
        return False
    return node.start < stop and node.stop > start


def _record_span(record):
    if not record.intervals:
        return _INFINITY, -_INFINITY
    starts = [record.time_s + span.start_s for span in record.intervals]
    stops = [record.time_s + span.start_s + span.duration_s
             for span in record.intervals]
    return min(starts), max(stops)


def _pair_key(record):
    return tuple(sorted((record.port_a, record.port_b)))


def _signature_key(record, bucket):
    spans = tuple((span.start_s, span.duration_s)
                  for span in record.intervals)
    return _pair_key(record), spans, bucket


def _normal_bucket(normal):
    if normal is None:
        return None
    return tuple(math.floor(value / _NORMAL_BUCKET) for value in normal)


def _normal_buckets(normal):
    if normal is None:
        return (None,)
    center = _normal_bucket(normal)
    ranges = [range(value - 1, value + 2) for value in center]
    return tuple(product(*ranges))


def _signature_position(owner, record, bucket, start, stop, ignored):
    tree = owner._signatures.get(_signature_key(record, bucket))
    if tree is None:
        return None
    return tree.query(start, stop, ignored, owner)


def _choose_position(found, position):
    if position is None:
        return found
    return position if found is None else min(found, position)

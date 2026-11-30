"""Slots and waves: how one process runs several tasks, and what may share a simulation.

A **slot** is a request: this task, this many environments, this many episodes, driven by this controller. A **wave** is the
unit a process can actually run — one simulation, one task config, one seed — and it is derived from the slots rather
than declared, because what can share a simulation is a property of the stack and not of the caller's ambition:

* one process holds **one live simulation** (see :mod:`runtime.cfg`), so waves run *one after another*, each environment
  closed — which releases the singleton — before the next is built;
* inside a wave every environment is a replica of one scene built from **one config**, so two slots may share a
  simulation only if their task id, their overrides and their seed agree. Their *controllers* may differ, and that is the
  point: a comparison between two controllers runs both on the same byte-identical layouts, in one process, at the width of
  the GPU rather than one controller per Python process.

This module is deliberately pure — no config classes, no simulator, no third-party import — so the grouping and the
validation are unit-testable on a machine with no GPU, which is where the mistakes are.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

__all__ = ["PlanError", "RunPlan", "TaskSlot", "Wave", "slot_from_spec"]


class PlanError(ValueError):
    """Raised when a run plan cannot be honoured as written."""


def _canonical(overrides: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """Returns a hashable, order-insensitive key for a slot's overrides.

    The *representations* of the values are keyed, not the values: an override may be a list or a dict, and the key only
    has to distinguish two different override sets, which it does because two configs built from equal values have equal
    representations.

    Args:
        overrides: Task config field to value.

    Returns:
        Sorted ``(field, repr(value))`` pairs.
    """
    return tuple(sorted((str(name), repr(value)) for name, value in overrides.items()))


@dataclass(frozen=True, slots=True)
class TaskSlot:
    """One task's share of a run.

    Attributes:
        task_id: A registered task id.
        num_envs: Environments this slot owns [-]. It becomes a contiguous range of the wave's env indices, which is
            what lets several controllers be compared on the same scene.
        episodes: Episodes this slot records before it is finished [-], counted **across all of its environments** and
            not per environment: 256 environments asked for 256 episodes stop after one round of them, because they
            finish together. A batch that finishes on one step is recorded whole, so a slot can overshoot its target by
            less than one round rather than lose what the simulation already produced.
        controller: Controller name, one of :data:`control.CONTROLLERS` (kept as a string here so this module stays
            pure). A model policy is not named here: it is built and wrapped, and the wrapper is the controller.
        seed: Seed override for this slot, or ``None`` to take the instance's. A slot that differs here cannot share a
            simulation with one that does not — the seed decides every environment's layout at once — so it forms its
            own wave.
        slot_id: Name used in the log and in requirement errors. Empty means "derive one from the position".
        overrides: Task config fields to write before the instance applies its own. Two slots that differ here cannot
            share a simulation, for the same reason: one wave is one config.
    """

    task_id: str
    num_envs: int = 1
    episodes: int = 1
    controller: str = "zero"
    seed: int | None = None
    slot_id: str = ""
    overrides: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Returns the slot as a JSON-serializable dictionary.

        Returns:
            Field name to value.
        """
        return {
            "task_id": self.task_id,
            "num_envs": int(self.num_envs),
            "episodes": int(self.episodes),
            "controller": self.controller,
            "seed": None if self.seed is None else int(self.seed),
            "slot_id": self.slot_id,
            "overrides": {str(k): str(v) for k, v in self.overrides.items()},
        }


@dataclass(frozen=True, slots=True)
class Wave:
    """One simulation: a task, a config, a seed, and the slots that share them.

    Attributes:
        index: Position of this wave in the plan, from zero.
        task_id: The task every slot in the wave runs.
        seed: Seed override carried by the wave's slots, or ``None`` for the instance's.
        overrides: The overrides every slot in the wave declared.
        slots: The slots, in plan order.
    """

    index: int
    task_id: str
    seed: int | None
    overrides: Mapping[str, Any]
    slots: tuple[TaskSlot, ...]

    @property
    def num_envs(self) -> int:
        """Total environments this wave builds [-]."""
        return sum(slot.num_envs for slot in self.slots)

    @property
    def episodes(self) -> int:
        """Episodes the whole wave runs [-], i.e. the sum over its slots."""
        return sum(slot.episodes for slot in self.slots)

    @property
    def controller(self) -> str | None:
        """The slot controller if every slot agrees on one, else ``None``.

        ``None`` is not an error — a wave exists precisely so that two controllers can share a scene — but it is what the
        runner branches on when it routes actions per slot.
        """
        names = {slot.controller for slot in self.slots}
        return names.pop() if len(names) == 1 else None

    def ranges(self) -> tuple[tuple[int, int], ...]:
        """Returns each slot's contiguous ``(start, stop)`` range of the wave's env indices.

        Returns:
            One half-open range per slot, in slot order, covering ``[0, num_envs)`` without gaps or overlap.
        """
        out: list[tuple[int, int]] = []
        start = 0
        for slot in self.slots:
            out.append((start, start + slot.num_envs))
            start += slot.num_envs
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        """Returns the wave as a JSON-serializable dictionary.

        Returns:
            Field name to value, including the slot ranges.
        """
        return {
            "index": self.index,
            "task_id": self.task_id,
            "seed": None if self.seed is None else int(self.seed),
            "overrides": {str(k): str(v) for k, v in self.overrides.items()},
            "num_envs": self.num_envs,
            "ranges": [list(pair) for pair in self.ranges()],
            "slots": [slot.to_dict() for slot in self.slots],
        }


@dataclass(frozen=True, slots=True)
class RunPlan:
    """An ordered set of slots, and the waves they collapse into.

    Attributes:
        slots: The slots, in the order the caller declared them. Wave order follows first appearance, so a plan reads
            top to bottom as the sequence of simulations a process will actually build.
    """

    slots: tuple[TaskSlot, ...]

    @property
    def num_envs(self) -> int:
        """The widest wave in the plan [-], i.e. the parallelism the run actually reaches."""
        return max((wave.num_envs for wave in self.waves()), default=0)

    def slot_ids(self) -> tuple[str, ...]:
        """Returns each slot's name, deriving one from its position where it has none.

        Returns:
            One name per slot, in plan order.
        """
        seen: dict[str, int] = {}
        out: list[str] = []
        for slot in self.slots:
            if slot.slot_id:
                out.append(slot.slot_id)
                continue
            index = seen.get(slot.task_id, 0)
            seen[slot.task_id] = index + 1
            out.append(f"{slot.task_id}#{index}")
        return tuple(out)

    def waves(self) -> tuple[Wave, ...]:
        """Groups the slots into the simulations a process would build, in order.

        Slots share a wave when their task id, their overrides and their seed agree — that is exactly when one built
        scene can serve both. The grouping is stable: a wave is emitted at the position of its first slot.

        Returns:
            The waves, in order.
        """
        keys: list[tuple[str, tuple[tuple[str, str], ...], int | None]] = []
        groups: list[list[TaskSlot]] = []
        for slot in self.slots:
            key = (slot.task_id, _canonical(slot.overrides), slot.seed)
            if key in keys:
                groups[keys.index(key)].append(slot)
            else:
                keys.append(key)
                groups.append([slot])
        waves: list[Wave] = []
        for index, (key, members) in enumerate(zip(keys, groups, strict=True)):
            task_id, _overrides_key, seed = key
            waves.append(
                Wave(
                    index=index,
                    task_id=task_id,
                    seed=seed,
                    overrides=dict(members[0].overrides),
                    slots=tuple(members),
                )
            )
        return tuple(waves)

    def names_for(self, wave: "Wave") -> tuple[str, ...]:
        """Returns the declared names of one wave's slots, in slot order.

        A wave holds references to its plan's slots, so the names come from the plan's own derivation rather than from
        re-deriving them per wave: a slot with an explicit name beside unnamed siblings would otherwise be renamed by
        its position inside the wave.

        Args:
            wave: A wave built from this plan's slots.

        Returns:
            One name per slot.
        """
        lookup = {id(slot): name for slot, name in zip(self.slots, self.slot_ids(), strict=True)}
        return tuple(lookup[id(slot)] for slot in wave.slots)

    def validate(self, *, known_task_ids: Iterable[str] | None = None) -> None:
        """Checks the plan can be run, raising on the first problem found.

        Args:
            known_task_ids: Registered task ids to check membership against, or ``None`` to skip that check. The
                registry is passed in rather than imported so this module stays independent of the task layer.

        Raises:
            PlanError: If the plan is empty, a slot's counts are not positive, two explicit slot ids collide, or a task
                id is not registered.
        """
        if not self.slots:
            raise PlanError("a run plan needs at least one slot")
        known = None if known_task_ids is None else set(known_task_ids)
        for slot, slot_id in zip(self.slots, self.slot_ids(), strict=True):
            if int(slot.num_envs) < 1:
                raise PlanError(f"slot {slot_id!r}: num_envs must be positive, got {slot.num_envs}")
            if int(slot.episodes) < 1:
                raise PlanError(f"slot {slot_id!r}: episodes must be positive, got {slot.episodes}")
            if known is not None and slot.task_id not in known:
                raise PlanError(
                    f"slot {slot_id!r}: task id {slot.task_id!r} is not registered; known ids are {sorted(known)}"
                )
        explicit = [slot.slot_id for slot in self.slots if slot.slot_id]
        duplicated = sorted({name for name in explicit if explicit.count(name) > 1})
        if duplicated:
            raise PlanError(f"duplicate slot ids {duplicated}; a slot's name has to identify it in the log")

    def to_dict(self) -> dict[str, Any]:
        """Returns the plan and its waves as a JSON-serializable dictionary.

        The declared slots are written as they were declared — a derived name is *not* folded back into them, because
        that would turn a derived name into a declared one and a reloaded plan would no longer equal the plan it came
        from. The derived names travel beside them, in ``slot_names``.

        Returns:
            ``{"slots": [...], "slot_names": [...], "waves": [...]}``.
        """
        return {
            "slots": [slot.to_dict() for slot in self.slots],
            "slot_names": list(self.slot_ids()),
            "waves": [wave.to_dict() for wave in self.waves()],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunPlan":
        """Builds a plan from the ``slots`` list of a JSON document.

        Args:
            payload: A mapping with a ``"slots"`` sequence of slot mappings.

        Returns:
            The plan.

        Raises:
            PlanError: If the payload has no ``slots`` list.
        """
        raw = payload.get("slots")
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise PlanError("a plan document needs a 'slots' list")
        slots = []
        for entry in raw:
            if not isinstance(entry, Mapping) or "task_id" not in entry:
                raise PlanError(f"a slot needs at least a 'task_id': got {entry!r}")
            slots.append(
                TaskSlot(
                    task_id=str(entry["task_id"]),
                    num_envs=int(entry.get("num_envs", 1)),
                    episodes=int(entry.get("episodes", 1)),
                    controller=str(entry.get("controller", "zero")),
                    seed=None if entry.get("seed") is None else int(entry["seed"]),
                    slot_id=str(entry.get("slot_id", "")),
                    overrides=dict(entry.get("overrides", {})),
                )
            )
        return cls(slots=tuple(slots))


def _int_field(text: str, field: str, value: str, default: int) -> int:
    """Reads one integer field of a slot specification, or its default when empty.

    Args:
        text: The whole specification, for the error message.
        field: Field name, for the error message.
        value: The field's text.
        default: Value to use when the field is empty.

    Returns:
        The parsed value.

    Raises:
        PlanError: If the field is not an integer.
    """
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        raise PlanError(f"slot spec {text!r}: {field} must be an integer, got {value!r}") from None


def slot_from_spec(text: str) -> TaskSlot:
    """Parses one command-line slot specification.

    Grammar: ``[NAME@]TASK[:ENVS[:EPISODES[:CONTROLLER[:SEED]]]]``, so every field but the task id may be left out and the
    defaults of :class:`TaskSlot` apply. Written for a shell, where a full plan document is awkward::

        OSL-MoveCup-Franka-Warp-v0:64:8:scripted:11
        scripted@OSL-MoveCup-Franka-Warp-v0:64:8:scripted
        OSL-MoveCup-Franka-Warp-v0

    Args:
        text: The specification.

    Returns:
        The slot.

    Raises:
        PlanError: If a field is not an integer where one is expected, or the grammar does not match.
    """
    slot_id = ""
    body = text.strip()
    if "@" in body:
        slot_id, _, body = body.partition("@")
    parts = body.split(":")
    if not parts[0]:
        raise PlanError(f"slot spec {text!r} has no task id")
    if len(parts) > 5:
        raise PlanError(f"slot spec {text!r} has more than five fields; see the grammar in slot_from_spec")
    num_envs = _int_field(text, "num_envs", parts[1] if len(parts) > 1 else "", 1)
    episodes = _int_field(text, "episodes", parts[2] if len(parts) > 2 else "", 1)
    seed_text = parts[4] if len(parts) > 4 else ""
    if seed_text and not seed_text.lstrip("+-").isdigit():
        raise PlanError(f"slot spec {text!r}: seed must be an integer, got {seed_text!r}")
    seed = int(seed_text) if seed_text else None
    controller = parts[3] if len(parts) > 3 and parts[3] else "zero"
    return TaskSlot(
        task_id=parts[0], num_envs=num_envs, episodes=episodes, controller=controller, seed=seed, slot_id=slot_id
    )

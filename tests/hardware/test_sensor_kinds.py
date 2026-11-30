"""`hardware/sensors/kinds.py`: a sensor is one entry, one registered kind, and that kind's own fields.

`docs/02-tasks` §13 states the design — a task config's ``sensors:`` block is the one place a sensor is defined — and
this file pins the mechanism that makes it extensible rather than a two-case branch. A kind is a **registry row**: the
entry states which one it is, and the row is what says which of the entry's fields are its own, which scene field the
entry becomes, and what config it builds. So a sensor this framework does not ship is declared in a sheet like any other,
and `tasks/cfg.py` and `tasks/kit.py` do not change for it — that is the claim the last group here executes, by
registering a third kind inside a test and loading a task config that declares one.

Three groups, one claim each:

* **the entry's own rules** — the name it must be, the kind it must name, the fields and the role that kind offers.
* **what a kind is asked** — the field an entry becomes, the fields it states, and the round trip a manifest's own
  statement makes (:meth:`hardware.sensors.kinds.SensorCfg.from_statement`).
* **the mechanism, end to end** — a kind registered here, declared in a YAML task config, and landed in the scene by
  :func:`tasks.kit.bind_sensors` beside a camera entry from the same shipped sheet.

No scene is built: every case below is a config build, so nothing here needs a GPU, an asset set or a simulator.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest
import yaml

import hardware.sensors.kinds as kinds
from deps import SensorBaseCfg, configclass
from hardware.sensors.kinds import (
    AUDIO_FIELDS,
    CAMERA_FIELDS,
    CONTACT_FIELDS,
    ROLE_OBSERVE,
    ROLE_RECORD,
    SHARED_FIELDS,
    TACTILE_FIELDS,
    SensorCfg,
    SensorKind,
    kind_names,
    sensor_kind,
)
from tasks.cfg import CONTROL_HZ
from tasks.config_file import ConfigFileError, load_task_config, read_task_config

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The shipped sheet: what the third-kind case composes from, so every other entry in it is the measured one."""


# ------------------------------------------------------------------------------------------------------------
# The entry's own rules.
# ------------------------------------------------------------------------------------------------------------


def test_the_registry_is_the_kinds_this_framework_ships_and_their_roles() -> None:
    """Three rows today, and the roles are the rows' own: a camera's frames may be declined, a jaw reading may not.

    The contact kind's empty role tuple is a statement rather than a gap (the privileged group reads
    ``gripper_contact_forces``, so a contact sensor is built because it was declared), which is why it is asserted here
    beside the camera's two and the tactile kind's one. A pad is built and recorded and is not an observation group:
    nothing trains on one yet.
    """
    assert kind_names() == ("audio", "camera", "contact", "tactile")
    assert sensor_kind("audio").name == "audio"
    assert sensor_kind("camera").name == "camera"
    assert sensor_kind("contact").name == "contact"
    assert sensor_kind("tactile").name == "tactile"
    assert sensor_kind("audio").roles == (ROLE_OBSERVE, ROLE_RECORD)
    assert sensor_kind("camera").roles == (ROLE_OBSERVE, ROLE_RECORD)
    assert sensor_kind("contact").roles == ()
    assert sensor_kind("tactile").roles == (ROLE_OBSERVE, ROLE_RECORD)


def test_a_kind_no_row_carries_is_refused_by_name() -> None:
    """A kind is code and a file *names* one, so the misspelling is a message rather than a sensor nothing builds.

    ``taxel`` is not a kind this framework registers — it is the name that stands in for "somebody else's kind" in this
    file, which is why the third-kind case below registers it.
    """
    with pytest.raises(ValueError) as refused:
        sensor_kind("taxel")
    assert "camera" in str(refused.value) and "contact" in str(refused.value)

    with pytest.raises(ValueError):
        SensorCfg(name="pad", kind="taxel", bodies="panda_hand")


@pytest.mark.parametrize("name", ["", "   ", " wrist", "wrist ", "wri st", "robot/hand"])
def test_a_name_that_is_not_one_word_is_refused(name: str) -> None:
    """A name becomes a scene attribute, half a prim path and a data key, so an entry's name is one word.

    The rule the entry class enforces for **every** kind. A camera's kind adds one of its own on top — a view name is an
    identifier, because ``camera_<name>`` has to be one — and that check belongs to the camera tier rather than here
    (:func:`hardware.sensors.camera.camera_entity_name`), which is why a contact entry is not asked for one.
    """
    with pytest.raises(ValueError):
        SensorCfg(name=name, kind="contact", bodies="panda_hand")


def test_a_field_of_another_kind_is_refused_with_both_kinds_named() -> None:
    """An entry states its own kind's fields: a camera that states ``bodies`` is a statement about another sensor.

    Both directions, because the check is the entry's rather than either kind's: the field set difference is read off
    the two rows, so neither kind has to know the other's fields.
    """
    with pytest.raises(ValueError) as refused:
        SensorCfg(name="wrist", kind="camera", bind="world", bodies="panda_hand")
    assert "camera" in str(refused.value) and "bodies" in str(refused.value)

    with pytest.raises(ValueError) as refused:
        SensorCfg(name="jaws", kind="contact", bodies="panda_hand", eye=(0.0, 0.0, 0.1))
    assert "contact" in str(refused.value) and "eye" in str(refused.value)


def test_a_foreign_field_left_at_its_own_default_is_the_one_statement_the_check_cannot_see() -> None:
    """The documented hole, and it is the loader's shape rather than a weakness: a file states what it states.

    ``deps.settings`` passes only the settings a file wrote, so a foreign field set to the value its class declares is
    the same object as leaving it out and is read as "nothing was said". The check is by *value* for exactly that reason,
    which is why the module docstring says a field another kind declares is refused when the entry *states* one.
    """
    entry = SensorCfg(name="jaws", kind="contact", bodies="panda_hand", width=None, eye=())
    assert entry.name == "jaws" and entry.kind_row().name == "contact"


def test_a_role_the_kind_does_not_offer_is_refused() -> None:
    """A role is a statement about a sensor the kind must be able to offer, and a kind that offers none refuses all.

    The camera's two roles are what a study chooses between; a role that is not one of them, and any role at all on the
    contact kind, are refusals by name rather than settings that would never land.
    """
    assert SensorCfg(name="wrist", kind="camera", role=ROLE_OBSERVE).role == ROLE_OBSERVE
    assert SensorCfg(name="wrist", kind="camera", role=ROLE_RECORD).role == ROLE_RECORD
    assert SensorCfg(name="wrist", kind="camera").role == "", "no role stated is the kind's own default"

    with pytest.raises(ValueError) as refused:
        SensorCfg(name="wrist", kind="camera", role="listen")
    assert "listen" in str(refused.value)

    with pytest.raises(ValueError) as refused:
        SensorCfg(name="jaws", kind="contact", bodies="panda_hand", role=ROLE_OBSERVE)
    assert "none" in str(refused.value), "a kind that offers no role says so rather than listing an empty list"


# ------------------------------------------------------------------------------------------------------------
# What a kind is asked and what it answers.
# ------------------------------------------------------------------------------------------------------------


def test_every_schema_field_belongs_to_one_kind_and_every_kind_field_is_in_the_schema() -> None:
    """The entry class and the kinds' field lists are one statement read twice, so neither may drift.

    A field of :class:`SensorCfg` that no kind claims stops being checked by ``__post_init__`` — the check is "is this
    field *another* kind's?", so an unclaimed field is one every kind may state and no kind reads. The other direction is
    the loader's: a kind's field the class does not declare is refused by ``deps.settings`` before the kind ever sees the
    entry, which is the one line of Python a kind with a new field adds.

    **Five fields two or three kinds share, and each is a word rather than a collision**: every sensor refreshes on a
    period (``update_period``), is bolted to something (``bind``), is drawn by an implementation (``renderer``) and —
    where it is photographed at all — is sampled on a ``width`` x ``height`` grid. What each kind adds is what it is
    *of*: a mount and a lens, a body expression, or a pad asset and its optics. Two of the five are not even the same
    kind of thing: a camera's ``bind`` is a scene entity and a tactile sensor's is a body name, and a camera's
    ``renderer`` is a backend handed rays while a pad's is a cast this tier owns — at its own coat, or at the model's
    shapes when the entry says so (``cast_at``, `docs/04-hardware` §14.9) — which is what ``SensorKind.bind_frame`` is
    for on the one, and the tier's own two tables on the other.
    """
    declared = {field.name for field in fields(SensorCfg)}
    claimed = set(SHARED_FIELDS) | set(AUDIO_FIELDS) | set(CAMERA_FIELDS) | set(CONTACT_FIELDS) | set(TACTILE_FIELDS)
    assert declared == claimed, (
        f"the entry class declares {sorted(declared - claimed)}, which no kind claims, and the kinds claim "
        f"{sorted(claimed - declared)}, which the class does not declare"
    )
    shared = set(CAMERA_FIELDS) & set(TACTILE_FIELDS)
    assert shared == {"renderer", "bind", "width", "height", "update_period"}, (
        "the vocabulary the camera and the pad share, and nothing else"
    )
    assert set(CONTACT_FIELDS) & (set(CAMERA_FIELDS) | set(TACTILE_FIELDS)) == {"update_period"}, (
        "the contact kind's own fields are its own"
    )


def test_the_kind_names_the_scene_field_its_entry_becomes() -> None:
    """A kind owns the naming rule, which is why the binder never spells a prefix out.

    A camera's entry becomes ``camera_<name>`` because that is what the recording, the spec and every frame reader
    already address; a contact entry *is* its own name. The refusal is the camera tier's own check, reached through the
    kind's ``field`` rather than duplicated by the binder.
    """
    assert sensor_kind("camera").field("wrist") == "camera_wrist"
    assert sensor_kind("contact").field("jaws") == "jaws"
    with pytest.raises(ValueError):
        sensor_kind("camera").field("wrist cam")


def test_stated_is_the_kinds_own_fields_in_the_kinds_own_order() -> None:
    """What a manifest records and a builder reads: the fields this entry states something for, in the kind's order.

    Stated in a different order than they come back in, because the order is the kind's rather than the file's — a
    manifest that varied with a YAML file's key order would be a second source of the same statement.
    """
    camera = SensorCfg(
        name="wrist",
        kind="camera",
        width=320,
        height=180,
        fov_deg=73.7398,
        projection="perspective",
        up=(1.0, 0.0, 0.0),
        lookat=(0.0, 0.0, 0.1084),
        eye=(0.0, 0.0, 0.0084),
    )
    assert camera.stated() == ("eye", "lookat", "up", "projection", "fov_deg", "width", "height")

    contact = SensorCfg(name="jaws", kind="contact", history_length=4, bodies="panda_.*finger")
    assert contact.stated() == ("bodies", "history_length")

    assert SensorCfg(name="wrist", kind="camera").stated() == (), "an entry that states nothing states nothing"


def test_a_manifest_statement_round_trips_through_from_statement() -> None:
    """The reader's half of a recording: a run writes what each camera *was*, and this rebuilds the entry from it.

    Two conventions of the manifest are undone rather than carried: a sequence arrives as a JSON list where the entry's
    field is a tuple, and a ``null`` on ``bind``/``frame`` is how the manifest writes "nothing stated" where the entry's
    default is ``""``. A field the statement leaves out stays at its own default — which is how "the tier's own near
    plane" survives the round trip.
    """
    entry = SensorCfg(
        name="wrist",
        kind="camera",
        bind="Robot/panda_hand",
        eye=(0.0, 0.0, 0.0084),
        lookat=(0.0, 0.0, 0.1084),
        up=(1.0, 0.0, 0.0),
        projection="perspective",
        fov_deg=73.7398,
        width=480,
        height=270,
        clipping_range=(0.0574, 1000.0),
    )
    statement = {name: getattr(entry, name) for name in entry.stated()}
    as_json = {name: (list(value) if isinstance(value, tuple) else value) for name, value in statement.items()}
    assert SensorCfg.from_statement("wrist", "camera", as_json) == entry

    without_near_plane = {name: value for name, value in as_json.items() if name != "clipping_range"}
    assert SensorCfg.from_statement("wrist", "camera", without_near_plane).clipping_range == ()

    nothing_stated = SensorCfg.from_statement("scene", "camera", {"bind": None, "frame": None})
    assert (nothing_stated.bind, nothing_stated.frame) == ("", "")

    with pytest.raises(ValueError):
        SensorCfg.from_statement("jaws", "contact", {"bodies": "panda_hand", "width": 320})


# ------------------------------------------------------------------------------------------------------------
# The mechanism, end to end: a third kind, declared in a sheet.
# ------------------------------------------------------------------------------------------------------------


@configclass
class _PadCfg(SensorBaseCfg):
    """What the kind this file registers builds: a sensor config, so the binder holds it like any other.

    Nothing in this framework knows it, which is the point — so it is the smallest thing that *is* a sensor entity, a
    :class:`~deps.SensorBaseCfg` at a prim path. No scene is built here, so its ``class_type`` is never asked for.
    """

    prim_path: str = "{ENV_REGEX_NS}/Pad"


class _TaxelKind(SensorKind):
    """A further kind, registered by this file and nowhere else: the registry row a sensor this framework does not ship is.

    It names its scene field (``taxel_<name>`` — neither shipped kind's convention), states which of the entry's fields
    are its own, and builds from the run-wide context it is handed, which is every question the binder asks a kind. Its
    name is deliberately one no row carries: the framework ships three kinds and this file's fourth is what proves a
    kind is a registry row, so a name that were also a shipped one would be proving something else.
    """

    name = "taxel"
    fields = ("bodies", "update_period")
    roles = ()

    def __init__(self) -> None:
        self.built: list[tuple[str, dict[str, Any]]] = []

    def field(self, name: str) -> str:
        """Returns the scene entity one taxel entry becomes, under this kind's own prefix."""
        return f"taxel_{name}"

    def build(self, entry: SensorCfg, **context: Any) -> _PadCfg:
        """Returns the config one entry becomes, and records the context it was handed."""
        self.built.append((entry.name, dict(context)))
        return _PadCfg(prim_path=f"{{ENV_REGEX_NS}}/Pad_{entry.name}")


@pytest.fixture
def third_kind(monkeypatch: pytest.MonkeyPatch) -> _TaxelKind:
    """Registers a kind this framework does not ship, for the length of one test."""
    kind = _TaxelKind()
    shipped = kinds._registry()
    monkeypatch.setattr(kinds, "_registry", lambda: {**shipped, kind.name: kind})
    return kind


def _sheet_with_a_pad(tmp_path: Path, **entry: Any) -> Path:
    """Returns the shipped sheet plus one entry of the kind :class:`_TaxelKind` registers.

    Composed from the shipped sheet rather than written out, so every other entry in the block — both measured camera
    mounts, both contact sensors — is the one the repository ships and this case is only about the new one.
    """
    spec = read_task_config(SHEET)
    data = {"task": spec.task_id, **spec.settings}
    block = dict(data["sensors"])
    block["entries"] = [*block["entries"], {"name": "pad", "kind": "taxel", "bodies": "panda_hand", **entry}]
    data["sensors"] = block
    path = tmp_path / "third-kind.yml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_a_third_kind_is_declared_in_a_sheet_and_built_beside_a_camera(tmp_path: Path, third_kind) -> None:
    """The whole mechanism: a kind no module names, declared in a YAML task config, built by the shipped binder.

    The entry lands as the scene field *its kind* named, the camera entry from the same block is built beside it, and the
    builder is handed the run-wide statements a kind may read. Nothing in `tasks/cfg.py` or `tasks/kit.py` knows the word
    ``taxel``: the binder asks each entry's row for a field, a role and a builder, which is what makes a further sensor
    a declaration rather than a code path.
    """
    cfg = load_task_config(_sheet_with_a_pad(tmp_path))

    entry = cfg.sensors.entry("pad")
    assert entry is not None and entry.kind == "taxel"
    assert entry.bodies == "panda_hand"
    assert entry.stated() == ("bodies",), "the kind's own fields, in the kind's own order"
    assert "taxel" in kind_names(), "the row is what the name resolves through"

    built = getattr(cfg.scene, "taxel_pad", None)
    assert built is not None, "the scene field is the one the kind named"
    assert built.prim_path.endswith("Pad_pad")
    assert getattr(cfg.scene, "camera_wrist", None) is not None, "the camera entry in the same block is still built"
    assert getattr(cfg.scene, "contact", None) is not None, "and so are the contact entries it carries"

    [(name, context)] = third_kind.built
    assert name == "pad"
    assert context["renderer"] == cfg.sensors.renderer, "the run-wide backend is the kind's to read"
    assert (context["projection"], context["fov_deg"]) == (None, None)
    assert context["update_period"] == pytest.approx(1.0 / CONTROL_HZ), "the cadence is the run's, not the entry's"


def test_a_field_the_entry_class_does_not_declare_is_refused_before_a_kind_sees_it(tmp_path: Path, third_kind) -> None:
    """The one Python edit a kind with a *new* field makes, and the refusal that says so.

    ``SensorCfg`` holds every kind's fields on **one** class, because Module 01's settings mechanism types a list of
    blocks against one element class (:mod:`hardware.sensors.kinds`). So a kind's field has to exist there before a file
    may state it, and ``taxels`` — which this file's kind did not take — is refused with the class's own field list
    rather than read as an entry field nothing declares.
    """
    with pytest.raises(ConfigFileError) as refused:
        load_task_config(_sheet_with_a_pad(tmp_path, taxels=4))
    assert "is not a setting of SensorCfg" in str(refused.value)
    assert "taxels" in str(refused.value), "the message names the setting it could not place"

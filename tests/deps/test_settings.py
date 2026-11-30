"""The settings-file mechanism itself, on blocks that are not a task's: frozen statements and lists of blocks.

`deps/settings.py` is the file half of the config mechanism, and the task tier was its first caller. Three things the
tiers need are not plain declared values: a configuration declared as a **frozen** `@dataclass` cannot be set field by
field, a field declared as a tuple of one block class is a **list of blocks** a file has to be able to write, and a
field the class declares **`None`** for is typed against its own annotation, because the declared value states nothing.

The classes below are the mechanism's own, deliberately: a test of the loader that imported `policy.encoders` would be
testing the model tier's classes as well, and the point here is that neither is named by the loader.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from deps.settings import ConfigFileError, build, read_settings, settle, verify


@dataclass(frozen=True, slots=True)
class Lens:
    """A frozen statement with two optional fields: the smallest thing that cannot be set in place."""

    projection: str | None = None
    fov_deg: float | None = None


@dataclass(frozen=True, slots=True)
class Camera:
    """A frozen block holding another frozen block, so the nested path is the one being exercised."""

    view: str = "wrist"
    lens: Lens = Lens()


@dataclass(frozen=True, slots=True)
class Block:
    """A frozen block with one field that has no declared default, like `policy.encoders.EncoderCfg.source`."""

    source: str
    name: str = "resnet"
    pretrained: bool = False

    def __post_init__(self) -> None:
        """Refuses a block that names no input, the way `EncoderCfg` does."""
        if not str(self.source).strip():
            raise ValueError("a block reads one input, so it names that input (source)")


@dataclass(frozen=True, slots=True)
class Holder:
    """The class a file types against: one required field, one tuple of blocks, one plain scalar."""

    observation_dim: int
    encoders: tuple[Block, ...] = ()
    chunk_size: int = 16


@dataclass(frozen=True, slots=True)
class Names:
    """A tuple of strings, so a list of mappings has no element class to be typed against."""

    names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Lenses:
    """A dict of frozen blocks, keyed by the view's own name."""

    lenses: dict[str, Lens] = field(default_factory=lambda: {"wrist": Lens(), "scene": Lens()})


@dataclass(frozen=True, slots=True)
class Gizmo:
    """A block an annotation names, for a field whose own class declares `None` for it."""

    kind: str = "gizmo"
    size: int = 1


@dataclass(frozen=True, slots=True)
class Loose:
    """Every field declared `None`: the annotation is then the only statement of what belongs in it.

    The shapes are one per member kind the mechanism reads - a block, the four scalars, a sequence, a union of two
    blocks, and an annotation that says nothing at all (`object`).
    """

    gizmo: Gizmo | None = None
    scale: float | None = None
    label: str | None = None
    flag: bool | None = None
    weights: tuple[float, ...] | None = None
    either: Gizmo | Lens | None = None
    anything: object | None = None


@dataclass(frozen=True, slots=True)
class Parent:
    """A parent declaring a field whose annotation resolves, for the subclass below to inherit."""

    gizmo: Gizmo | None = None


@dataclass(frozen=True, slots=True)
class Child(Parent):
    """A child carrying one annotation that does *not* resolve, which is what a `@configclass` subclass can carry.

    ``@configclass`` copies a parent's annotations into the subclass that inherits them, so a family's class holds names
    its own module never imported - the shared scene kit's ``robot: Any`` is one. Asking ``get_type_hints`` about the
    class *being built* then fails for every field that class inherited, which is the bug the test below holds.
    """

    broken: Undefined = None  # noqa: F821 - undefined on purpose: this annotation is what the test is about


def _write(tmp_path, text: str):
    path = tmp_path / "settings.yml"
    path.write_text(text, encoding="utf-8")
    return path


def test_reading_a_file_is_the_yaml_and_the_shape_and_nothing_else(tmp_path):
    """The light half: no class is named, so a file can be inspected before anything is imported."""
    source, data = read_settings(_write(tmp_path, "chunk_size: 32\n"))
    assert source.name == "settings.yml"
    assert data == {"chunk_size": 32}
    for body, fragment in (("", "is empty"), ("- a\n- b\n", "holds a list"), ("a: [1, 2\n", "not valid YAML")):
        with pytest.raises(ConfigFileError) as excinfo:
            read_settings(_write(tmp_path, body))
        assert fragment in str(excinfo.value), body


def test_a_frozen_block_is_rebuilt_rather_than_set(tmp_path):
    """The reason the mechanism is not three `setattr`s: a frozen dataclass refuses one, and its default is shared.

    ``fov_deg`` is declared ``None``, so its own annotation is what the file's number is typed against - which is also
    why ``200`` comes back a **float**: the value is a setting of a field annotated ``float | None``, and not whatever
    type the YAML reader happened to produce.
    """
    source = _write(tmp_path, "lens:\n  fov_deg: 200\n")
    _, data = read_settings(source)
    built = build(Camera, data, source)
    assert built.lens == Lens(fov_deg=200)
    assert isinstance(built.lens.fov_deg, float), "an integer in YAML is a float where a float is declared"
    assert built.lens is not Camera().lens, "the file changed the class's own default"
    assert Camera().lens.fov_deg is None, "the class default was left holding the file's setting"


def test_a_frozen_block_inside_a_declared_dict_is_rebuilt_too(tmp_path):
    """A dict of blocks is merged key by key, and each value is a frozen block like any other."""
    source, data = read_settings(_write(tmp_path, "lenses:\n  wrist:\n    projection: fisheye_equidistant\n"))
    built = build(Lenses, data, source)
    assert built.lenses["wrist"].projection == "fisheye_equidistant"
    assert built.lenses["scene"] == Lens(), "the sibling entry lost its own value"
    assert Lenses().lenses["wrist"].projection is None


def test_a_list_of_mappings_is_one_block_per_entry(tmp_path):
    """A tuple of one block class is what a file needs to write several of them, and the class is the annotation's."""
    source, data = read_settings(_write(tmp_path, "encoders:\n  - source: wrist\n  - {source: scene, name: timm}\n"))
    built = build(Holder, data, source, filled={"observation_dim": 17})
    assert built.encoders == (Block(source="wrist"), Block(source="scene", name="timm"))
    assert built.observation_dim == 17, "a field the file cannot state is the caller's"
    assert isinstance(built.encoders, tuple)


def test_a_block_entry_is_typed_against_the_block_class(tmp_path):
    """A typo inside an entry is named with its index and the fields that block has, like any other setting."""
    source, data = read_settings(_write(tmp_path, "encoders:\n  - {source: wrist, blocks: 3}\n"))
    with pytest.raises(ConfigFileError) as excinfo:
        build(Holder, data, source, filled={"observation_dim": 17})
    assert excinfo.value.setting == "encoders[0].blocks"
    assert "is not a setting of Block" in str(excinfo.value)


def test_a_block_entry_the_block_class_refuses_is_the_files_error(tmp_path):
    """`EncoderCfg` refuses an entry naming no source; the refusal is the file's, with the path and the index in it."""
    source, data = read_settings(_write(tmp_path, "encoders:\n  - {source: ''}\n"))
    with pytest.raises(ConfigFileError) as excinfo:
        build(Holder, data, source, filled={"observation_dim": 17})
    assert excinfo.value.setting == "encoders[0]"
    assert "is refused by Block" in str(excinfo.value)


def test_an_entry_that_leaves_out_a_required_field_is_refused_by_name(tmp_path):
    """A block entry is a whole block: the field its class has no default for is stated, and its absence is the file's."""
    source, data = read_settings(_write(tmp_path, "encoders:\n  - {name: timm}\n"))
    with pytest.raises(ConfigFileError) as excinfo:
        build(Holder, data, source, filled={"observation_dim": 17})
    assert excinfo.value.setting == "encoders[0]"
    assert "states no source" in str(excinfo.value)


def test_a_list_of_blocks_is_refused_where_the_element_class_is_named_nowhere(tmp_path):
    """A tuple of strings is not a list of blocks, and the file is told which of the two it wrote."""
    source, data = read_settings(_write(tmp_path, "names:\n  - a\n  - {b: 1}\n"))
    with pytest.raises(ConfigFileError) as excinfo:
        build(Names, data, source)
    assert "a list of blocks belongs in the config class" in str(excinfo.value)


def test_a_field_with_no_declared_default_is_the_callers_not_the_files(tmp_path):
    """`observation_dim` is the dataset's; a file that states it is refused with the reason rather than shadowed."""
    source, data = read_settings(_write(tmp_path, "observation_dim: 24\n"))
    with pytest.raises(ConfigFileError) as excinfo:
        build(Holder, data, source, filled={"observation_dim": 17})
    assert excinfo.value.setting == "observation_dim"
    assert "has no declared default" in str(excinfo.value)


def test_a_setting_the_caller_also_supplies_is_refused_rather_than_ordered(tmp_path):
    """Where the file *can* state a field the caller fills, the two statements are one too many."""
    source, data = read_settings(_write(tmp_path, "chunk_size: 32\n"))
    with pytest.raises(ConfigFileError) as excinfo:
        build(Holder, data, source, filled={"observation_dim": 17, "chunk_size": 8})
    assert excinfo.value.setting == "chunk_size"
    assert "stated by the file and supplied by the caller" in str(excinfo.value)


def test_settle_and_verify_are_the_two_halves_a_caller_that_assembles_its_own_arguments_needs(tmp_path):
    """A caller that fills part of the constructor from elsewhere checks it landed itself, with the same two calls."""
    source, data = read_settings(_write(tmp_path, "chunk_size: 32\n"))
    kwargs = settle(Holder, data, source)
    assert kwargs == {"chunk_size": 32}
    built = Holder(observation_dim=17, **kwargs)
    verify(built, data, kwargs, source)
    with pytest.raises(ConfigFileError) as excinfo:
        verify(Holder(observation_dim=17), data, kwargs, source)
    assert excinfo.value.setting == "chunk_size"
    assert "is derived or owned by something else" in str(excinfo.value)


def test_a_field_the_class_declares_none_for_is_typed_against_its_annotation(tmp_path):
    """Where the declared value states nothing, the annotation is what types the file's setting.

    That is the same principle as a block entry's field with no default, one case over, and it is what lets a scene
    setting such as ``vase`` be written as a flag: the field is ``RigidObjectCfg | bool | None``, and the value's own
    shape picks which member the file meant.
    """
    source, data = read_settings(
        _write(tmp_path, "gizmo: {size: 3}\nscale: 3\nlabel: wrist\nflag: true\nweights: [1, 2]\n")
    )
    built = build(Loose, data, source)
    assert built.gizmo == Gizmo(size=3), "a mapping builds the one block class the annotation names"
    assert built.gizmo.kind == "gizmo", "... merged into the class's own values, not replacing them"
    assert built.scale == 3.0 and isinstance(built.scale, float), "a number where `float | None` is declared"
    assert built.label == "wrist"
    assert built.flag is True
    assert built.weights == (1, 2), "a sequence is the tuple the annotation declares"


def test_a_scalar_no_member_of_the_annotation_fits_is_refused(tmp_path):
    """The hole this closes: a scalar written where the annotation names only a block, taken as written.

    ``scene.vase: 3`` built a config holding the integer 3, and the scene met it much later as a missing entity. The
    value is refused at the file now, because there is a statement to hold it to and it does not fit.
    """
    source, data = read_settings(_write(tmp_path, "gizmo: 3\n"))
    with pytest.raises(ConfigFileError) as excinfo:
        build(Loose, data, source)
    assert excinfo.value.setting == "gizmo"
    assert "has no member that fits a number" in str(excinfo.value)


def test_a_mapping_where_the_annotation_names_two_blocks_is_refused_by_name(tmp_path):
    """Which of two block classes a mapping builds is not something a file says, so it is refused rather than guessed.

    This is the shape of an observation term's ``noise``: ``NoiseCfg | NoiseModelCfg | None``.
    """
    source, data = read_settings(_write(tmp_path, "either: {size: 2}\n"))
    with pytest.raises(ConfigFileError) as excinfo:
        build(Loose, data, source)
    assert excinfo.value.setting == "either"
    assert "names 2 block classes (Gizmo, Lens)" in str(excinfo.value)


def test_an_annotation_that_says_nothing_leaves_a_scalar_as_the_file_wrote_it(tmp_path):
    """``object | None`` is a field nothing can be checked against: the one place the untyped reading still stands.

    A mapping is still refused there, because a structured value with nowhere to be checked is what the block class is
    for. Only a scalar passes through, which is what keeps a field of this shape as usable as it was.
    """
    source, data = read_settings(_write(tmp_path, "anything: 3\n"))
    assert build(Loose, data, source).anything == 3
    source, data = read_settings(_write(tmp_path, "anything: {a: 1}\n"))
    with pytest.raises(ConfigFileError) as excinfo:
        build(Loose, data, source)
    assert excinfo.value.setting == "anything"
    assert "declares no value" in str(excinfo.value)


def test_a_field_is_typed_where_its_own_class_carries_an_annotation_that_does_not_resolve(tmp_path):
    """One unresolvable annotation on a subclass must not cost a file the type of a field that class inherited.

    The field is the parent's, and the parent's module is where its annotation resolves; the walk over the MRO is what
    finds it. This is not hypothetical: a task family's scene class inherits `robot: Any` from the shared kit, so asking
    the class being built made every inherited scene setting untyped - `vase: 3` was accepted there, and was the reason
    the hole above was still open at the task tier.
    """
    source, data = read_settings(_write(tmp_path, "gizmo: {size: 2}\n"))
    built = build(Child, data, source)
    assert built.gizmo == Gizmo(size=2), "the parent's annotation typed the file's mapping"
    assert built.broken is None, "the field the file did not name kept its default"

"""`export/config.py`: the export half as a file, and how it composes with the tools' own flags.

The three layers are independent and the combination is the artefact (`docs/10-export` §1), so a file that states them
is a *study's* statement rather than a run's — and the one rule that makes it safe is that a field cannot be stated
twice. What is worth testing here is therefore the composition rather than the YAML: a field the file names is the
file's, a field only a flag names is the flag's, a field neither names is the tool's default, and a field both name is
refused by its own name.

Nothing here needs a simulator or a dataset: `export_settings` reads a file and rewrites an `argparse.Namespace`, and
`read_export_config` types one mapping.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from deps.settings import ConfigFileError
from export.config import DEFAULT_EXPORT, ExportCfg, read_export_config
from tools.run_task import export_settings

FLAGS = {
    "export": None,
    "export_config": None,
    "export_space": None,
    "export_representation": None,
    "export_chunk": None,
}


def _write(tmp_path: Path, body: str, name: str = "export.yml") -> Path:
    """Writes an export config and returns its path."""
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def _resolved(**given):
    """Returns ``(args, file)`` for one command line, with the export half resolved."""
    args = argparse.Namespace(**{**FLAGS, **given})
    return args, export_settings(args)


def test_a_field_the_file_leaves_out_is_the_tools_default(tmp_path):
    """An empty-ish file is a valid one: the class declares the tools' own defaults, so one field changes one thing."""
    assert DEFAULT_EXPORT == ExportCfg(("hdf5",), ("joint",), ("absolute",), 1)

    read = read_export_config(_write(tmp_path, "spaces: [ee]\n"))
    assert read.block.spaces == ("ee",)
    assert read.block.formats == ("hdf5",), "a field the file does not name keeps the tool's own default"
    assert read.block.chunk_size == 1
    assert read.stated == ("spaces",)
    assert read.path.name == "export.yml"


def test_the_file_states_every_layer_and_the_combinations_are_what_it_names(tmp_path):
    """The study's sheet: more than one of each, which is the whole reason the file exists rather than one flag."""
    read = read_export_config(
        _write(
            tmp_path,
            "formats: [hdf5, lerobot]\n"
            "spaces: [joint, ee]\n"
            "representations: [absolute, relative]\n"
            "chunk_size: 8\n",
        )
    )
    assert read.block.formats == ("hdf5", "lerobot")
    assert read.block.spaces == ("joint", "ee")
    assert read.block.representations == ("absolute", "relative")
    assert read.block.chunk_size == 8
    assert set(read.stated) == {
        "formats",
        "spaces",
        "representations",
        "chunk_size",
    }


def test_a_file_that_names_a_format_space_or_representation_this_exporter_lacks_is_refused(tmp_path):
    """The names are the registries' own, so a typo is a message that lists them rather than a dataset that is missing."""
    cases = (
        ("formats: [parquet]\n", "formats names ['parquet']", "['hdf5', 'lerobot', 'zarr']"),
        ("spaces: [screen]\n", "spaces names ['screen']", "['joint', 'ee']"),
        ("representations: [whatever]\n", "representations names ['whatever']", "['absolute', 'relative', 'delta']"),
        ("chunk_size: 0\n", "positive whole number", ""),
        ("format: hdf5\n", "is not a setting of ExportCfg", "formats"),
    )
    for body, fragment, also in cases:
        with pytest.raises(ConfigFileError) as excinfo:
            read_export_config(_write(tmp_path, body, name="bad.yml"))
        assert fragment in str(excinfo.value), (body, str(excinfo.value))
        if also:
            assert also in str(excinfo.value), "and it says what does exist"


def test_an_empty_list_is_an_export_with_nothing_to_write_rather_than_the_default(tmp_path):
    """`formats: []` is not "the default": it is a question with no answer, and it is refused where the file is read."""
    for field_name in ("formats", "spaces", "representations"):
        with pytest.raises(ConfigFileError) as excinfo:
            read_export_config(_write(tmp_path, f"{field_name}: []\n", name="empty.yml"))
        assert f"{field_name} is empty" in str(excinfo.value)
        assert "leave the field out" in str(excinfo.value), "and it says what to do instead"


def test_the_file_and_the_flags_split_by_field_and_a_clash_is_refused(tmp_path):
    """One setting, one home: what the file names is the file's, what only the flags name is theirs, both is refused."""
    path = _write(tmp_path, "representations: [relative]\nchunk_size: 16\n")

    # A clash names the field and both of its homes.
    with pytest.raises(ConfigFileError) as excinfo:
        _resolved(export_config=str(path), export_representation=["absolute"])
    assert excinfo.value.setting == "representations"
    assert "is stated here and as a flag" in str(excinfo.value)
    with pytest.raises(ConfigFileError) as excinfo:
        _resolved(export_config=str(path), export_chunk=4)
    assert excinfo.value.setting == "chunk_size"

    # A split is the ordinary case, and the halves compose.
    args, read = _resolved(export_config=str(path), export=["hdf5"], export_space=["ee"])
    assert read is not None and read.stated == ("representations", "chunk_size")
    assert args.export == ["hdf5"], "the flag states the format"
    assert args.export_space == ["ee"]
    assert args.export_representation == ["relative"], "and the file states the representation"
    assert args.export_chunk == 16


def test_a_file_that_states_a_format_exports_and_one_that_does_not_does_not(tmp_path):
    """Whether a run writes datasets at all is whether a format was named, and it is the one field with that meaning.

    This is what keeps `--export-config study.yml` from becoming an export: a sheet about the space a dataset would be
    in says nothing about wanting one, and the tool's default format must not be filled in behind the caller.
    """
    quiet, read = _resolved(export_config=str(_write(tmp_path, "spaces: [ee]\n")))
    assert quiet.export is None, "a file with no formats writes no dataset"
    assert read is not None, "and it was still read, and its refusals still apply"

    loud, _ = _resolved(export_config=str(_write(tmp_path, "formats: [zarr]\n", name="loud.yml")))
    assert loud.export == ["zarr"]


def test_a_run_that_asks_for_nothing_is_left_as_it_was():
    """No export flag and no export file is no export, and the flags keep whatever they were rather than being defaulted.

    Measured on the old argument set: `--export-space ee` on its own never wrote a dataset, because the export was
    gated on `--export`. That has to stay true now that the space is a field of the same statement.
    """
    args, read = _resolved()
    assert read is None
    assert (args.export, args.export_space, args.export_representation, args.export_chunk) == (
        None,
        None,
        None,
        None,
    )

    spaced, _ = _resolved(export_space=["ee"])
    assert spaced.export is None, "a space without a format is still no dataset"
    assert spaced.export_space == ["ee"]


def test_the_flags_alone_are_the_config_they_always_were():
    """The flags still compose without a file, which is what every existing invocation does."""
    args, read = _resolved(
        export=["lerobot"],
        export_space=["joint", "ee"],
        export_representation=["relative"],
        export_chunk=4,
    )
    assert read is None
    assert args.export == ["lerobot"]
    assert args.export_space == ["joint", "ee"]
    assert args.export_representation == ["relative"]
    assert args.export_chunk == 4


def test_the_conversion_tool_composes_the_same_two_statements(tmp_path):
    """`tools/convert_run.py` reads the same file with the same rule, through one implementation of it.

    The two tools have different flags (`--export`/`--space`/`--representation`/`--chunk` against the run's
    `--export-*`), so this is where the composition is checked against the *other* spelling: one shared
    `ExportConfigFile.resolve` is what keeps the two from drifting into two rules.
    """
    from tools.convert_run import _settings

    def convert(**given):
        fields = {"export": None, "export_config": None, "space": None, "representation": None, "chunk": None}
        return _settings(argparse.Namespace(**{**fields, **given}))

    # Nothing stated is the tool's own defaults, which is the file the tool did not read.
    assert convert() == ExportCfg(("hdf5",), ("joint",), ("absolute",), 1)

    # A file alone states every layer, and the run's own flags are the other spelling of the same fields.
    path = _write(tmp_path, "formats: [zarr]\nspaces: [ee]\nrepresentations: [delta]\nchunk_size: 8\n")
    assert convert(export_config=str(path)) == ExportCfg(("zarr",), ("ee",), ("delta",), 8)

    # A split, and a clash by the flag's own name.
    path = _write(tmp_path, "spaces: [ee]\n", name="split.yml")
    assert convert(export_config=str(path), export=["lerobot"]).formats == ("lerobot",)

    with pytest.raises(ConfigFileError) as excinfo:
        convert(export_config=str(path), space=["joint"])
    assert excinfo.value.setting == "spaces"
    with pytest.raises(ConfigFileError):
        convert(export_config=str(path), export=["parquet"])

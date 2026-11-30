"""`policy/config_file.py`: a model stated by a file, the sensor block it places, and the refusals around both.

A training run's architecture has always been a command line. The file is the other spelling of it, and what makes it
worth testing rather than reading is the translation: a file speaks the *configuration class's* field names, and the two
models keep their sensor side in two different shapes — ACT as four flat fields, Diffusion Policy as one
`policy.encoders.SensorsCfg` — so one file has to be placed in two places.

Nothing here builds a network: the classes are configurations, and the whole module is readable on a CPU.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from deps.settings import ConfigFileError
from policy import ACTConfig, DiffusionConfig, SensorsCfg
from policy.config_file import ModelConfigFile, read_model_config

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "examples" / "train-act" / "model.yml"

ACT = """model: act
chunk_size: 32
hidden_dim: 256
dim_feedforward: 1024
encoder_layers: 4
decoder_layers: 7
nheads: 8
latent_dim: 32
sensors:
  cameras: [wrist]
  backbone: resnet18
  pretrained: true
  encoders:
    - {source: wrist, name: timm, model: vit_tiny_patch16_224, pretrained: true}
"""

SENSORS = """sensors:
  cameras: [wrist]
  backbone: resnet18
  pretrained: true
  encoders:
    - {source: wrist, name: timm, model: vit_tiny_patch16_224, pretrained: true}
"""


def _write(tmp_path: Path, body: str, name: str = "model.yml") -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def _build(path: Path, *, chunk_size: int = 16, seed: int = 1):
    """Reads a file and builds the model it describes for a 27-channel observation and an 8-channel action."""
    return read_model_config(path).build(observation_dim=27, action_dim=8, chunk_size=chunk_size, seed=seed)


def test_a_file_that_only_names_its_model_is_that_class(tmp_path):
    """The smallest file is the class itself: the dataset's widths, the run's horizon, and no sensed input.

    A model's sensor side is the file's own statement and nothing else states it, so a file with no ``sensors:`` block
    is a model that reads state alone — which is what a run with no model file at all gets too.
    """
    built = _build(_write(tmp_path, "model: act\n"), chunk_size=32)
    assert built == ACTConfig(observation_dim=27, action_dim=8, chunk_size=32)
    assert built.sensors.cameras == () and not built.sensors.has_sensors


def test_a_file_speaks_the_classes_own_field_names_and_reaches_a_field_no_flag_has(tmp_path):
    """`chunk_size` is the flag's `--chunk`, and `pre_norm` is a setting a command line cannot state at all."""
    built = _build(_write(tmp_path, "model: act\nchunk_size: 8\npre_norm: true\ndropout: 0.0\n"), chunk_size=32)
    assert built.chunk_size == 8, "the file's horizon is the one that lands, not the run's"
    assert built.pre_norm is True
    assert built.dropout == 0.0


def test_a_diffusion_file_states_its_denoiser_as_a_block(tmp_path):
    """A denoiser is a nested frozen configuration, so the file reaches its width and depth as a block."""
    built = _build(
        _write(tmp_path, "model: dp\nchunk_size: 16\ndenoiser: {name: unet, width: 128, depth: 3}\nbeta_end: 0.01\n"),
        seed=5,
    )
    assert isinstance(built, DiffusionConfig)
    assert (built.denoiser.name, built.denoiser.width, built.denoiser.depth) == ("unet", 128, 3)
    assert built.beta_end == 0.01
    assert built.sample_seed == 5, "a file that states no seed takes the run's, which is what the flags do"


def test_the_sensor_block_is_placed_where_each_class_keeps_it(tmp_path):
    """One file, two shapes: ACT flattens the sensor side, Diffusion Policy holds the object itself."""
    act = _build(_write(tmp_path, ACT, name="act.yml"))
    assert act.cameras == ("wrist",) and act.backbone == "resnet18" and act.pretrained is True
    assert [encoder.describe() for encoder in act.encoders] == ["timm:vit_tiny_patch16_224[pretrained]"]
    assert act.sensors == SensorsCfg(cameras=("wrist",), backbone="resnet18", pretrained=True, encoders=act.encoders)

    dp = _build(_write(tmp_path, "model: dp\n" + SENSORS, name="dp.yml"))
    assert isinstance(dp, DiffusionConfig)
    assert dp.sensors.backbone == "resnet18" and dp.sensors.pretrained is True
    assert dp.sensors.cameras == ("wrist",)
    assert dp.sensors.encoders[0].model == "vit_tiny_patch16_224"


def test_a_block_that_names_no_cameras_is_a_model_that_reads_none(tmp_path):
    """The file is the only statement of the list, so a block without `cameras` is not "the run's list" any more."""
    run = _build(_write(tmp_path, "model: act\nsensors:\n  cameras: [wrist]\n", name="run.yml"))
    assert run.cameras == ("wrist",)
    assert run.backbone == "resnet18", "a camera read through the default is the default's own resnet"

    quiet = _build(_write(tmp_path, "model: act\nsensors:\n  backbone: resnet34\n", name="quiet.yml"))
    assert quiet.cameras == () and not quiet.sensors.has_sensors


def test_an_encoder_for_a_view_the_models_own_cameras_do_not_hold_is_refused(tmp_path):
    """The rule is the encoder tier's own and is not copied here: the block is built against its own camera list."""
    body = "model: act\nsensors:\n  cameras: [scene]\n  encoders:\n    - {source: wrist, name: resnet}\n"
    with pytest.raises(ConfigFileError) as excinfo:
        _build(_write(tmp_path, body, name="mismatch.yml"))
    assert "which this model's cameras ['scene'] do not hold" in str(excinfo.value)


def test_an_encoder_entry_is_a_whole_block_each_time(tmp_path):
    """A list of mappings under `encoders` is one `EncoderCfg` per entry, typed field by field."""
    body = (
        "model: act\n"
        "sensors:\n"
        "  cameras: [wrist, scene]\n"
        "  encoders:\n"
        "    - {source: wrist, name: timm, model: vit_tiny_patch16_224, options: [[dynamic_img_size, true]]}\n"
        "    - {source: scene, model: resnet34}\n"
    )
    built = _build(_write(tmp_path, body))
    first, second = built.encoders
    assert first.option_map() == {"dynamic_img_size": True}
    assert second.describe() == "resnet:resnet34"

    with pytest.raises(ConfigFileError) as excinfo:
        _build(_write(tmp_path, body.replace("source: scene, ", ""), name="typo.yml"))
    assert excinfo.value.setting == "encoders[1]"
    assert "states no source" in str(excinfo.value)


def test_the_flat_sensor_fields_are_refused_at_the_top_level(tmp_path):
    """`cameras` is real on ACT, so the refusal has to say where the sensor side belongs rather than "unknown"."""
    with pytest.raises(ConfigFileError) as excinfo:
        read_model_config(_write(tmp_path, "model: act\ncameras: [wrist]\n"))
    assert excinfo.value.setting == "cameras"
    assert "one 'sensors:' block" in str(excinfo.value)


def test_a_model_nothing_builds_is_refused_by_name(tmp_path):
    """`pi05` is declared and is not built, and the refusal says so rather than failing later inside a build."""
    with pytest.raises(ConfigFileError) as excinfo:
        read_model_config(_write(tmp_path, "model: pi05\n"))
    assert "['act', 'dp']" in str(excinfo.value) and "is declared and is not built" in str(excinfo.value)
    with pytest.raises(ConfigFileError) as excinfo:
        read_model_config(_write(tmp_path, "chunk_size: 8\n", name="untitled.yml"))
    assert "does not name its model" in str(excinfo.value)
    with pytest.raises(ConfigFileError) as excinfo:
        read_model_config(_write(tmp_path, "model: act\nsensors: [wrist]\n", name="block.yml"))
    assert excinfo.value.setting == "sensors"


def test_a_setting_the_class_cannot_hold_is_the_files_error_not_a_traceback(tmp_path):
    """A DP-only field under ACT, and a width its own heads cannot divide: both are the file's errors."""
    with pytest.raises(ConfigFileError) as excinfo:
        _build(_write(tmp_path, "model: act\ndiffusion_steps: 10\n", name="dpfield.yml"))
    assert "is not a setting of ACTConfig" in str(excinfo.value)
    with pytest.raises(ConfigFileError) as excinfo:
        _build(_write(tmp_path, "model: act\nhidden_dim: 7\n", name="width.yml"))
    assert "hidden_dim 7 does not divide into 8 heads" in str(excinfo.value)


def test_reading_a_model_file_imports_no_simulator():
    """Reading is the cheap half, for the same reason the task tier's is: a sweep's files are checked before GPU time."""
    program = (
        "import sys;"
        "from policy.config_file import read_model_config;"
        "spec = read_model_config(r'examples/train-act/model.yml');"
        "print(spec.model, sorted(spec.settings)[:3]);"
        "heavy = [m for m in ('newton', 'warp', 'omni', 'pxr', 'isaaclab', 'isaaclab_newton') "
        "if any(name == m or name.startswith(m + '.') for name in sys.modules)];"
        "print(heavy)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", program], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True
    )
    lines = completed.stdout.strip().splitlines()
    assert lines[0].startswith("act")
    assert lines[1] == "[]", f"reading a model file imported {lines[1]}"


def test_the_shipped_example_is_the_file_the_example_reads():
    """`examples/train-act/model.yml` is what `examples/train-act/run.sh` passes, and it is the state-only ACT."""
    spec: ModelConfigFile = read_model_config(EXAMPLE)
    assert spec.model == "act"
    built = spec.build(observation_dim=27, action_dim=8, chunk_size=32, seed=1)
    assert built.hidden_dim == 256 and built.chunk_size == 32 and built.decoder_layers == 7
    assert built.sensors.cameras == () and not built.sensors.has_sensors, "the example's run reads no camera"

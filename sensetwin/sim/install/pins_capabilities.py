"""The capability section of the declaration: what a run may choose, and what it loses without it.

Split out of :mod:`deps.pins`, which concatenates this tuple with the three beside it into the one table
:func:`deps.pins.declared_pins` returns. A model file's converter, an export format, a camera encoder, a viewer
and the planner are all here, each declaring the feature probe that is its real gate.
"""

from __future__ import annotations

from sensetwin.sim.install.pin_base import ANY, DOC, STACK, US, Pin, Tier, _f
from sensetwin.sim.install.pin_cuda import TORCH_INDEX

_CAPABILITY_PINS: tuple[Pin, ...] = (
    Pin(
        dist="diffusers", imports=("diffusers",), source=ANY,
        why="UMI-derived policy uses the installed DDIMScheduler API, probed directly.",
        tier=Tier.CAPABILITY,
        features=(_f("diffusers", "DDIMScheduler", "cosine diffusion and DDIM inference"),),
    ),
    Pin(
        dist="matplotlib", imports=("matplotlib",), specifier=">=3.10.3",
        source=STACK, carried="isaaclab", tier=Tier.CAPABILITY,
        why="isaaclab declares matplotlib>=3.10.3; multimodal inspection uses its labelled metric plots",
        features=(_f("matplotlib.figure", "Figure", "offline plots of measured multimodal channels"),),
    ),
    # ------------------------------------------------------------------------------------------------------------
    # Capabilities — each one is a feature a run can choose and the framework states the loss when it is absent.
    # ------------------------------------------------------------------------------------------------------------
    # Model files. A URDF or an MJCF is a *source* format and this stack simulates USD, so loading one means
    # converting it. IsaacLab's own ``UrdfFileCfg``/``MjcfFileCfg`` reach that conversion through Kit extensions
    # (``isaacsim.asset.importer.urdf`` / ``.mjcf``, enabled at spawn time through ``omni.kit.app``), and an app is
    # the one thing this framework does not have. These two libraries are the Kit-free half of the very same
    # pipeline — Isaac Sim's importer is built on ``urdf-usd-converter`` — and :mod:`deps.models` calls them directly,
    # which is what makes an URDF loadable here with nothing installed that needs an app.
    Pin(
        dist="urdf-usd-converter",
        environment="model-converters",
        imports=("urdf_usd_converter",),
        source=ANY,
        why=(
            "the library Isaac Sim's URDF importer is built on, called here without the importer: "
            "Converter().convert(urdf, out_dir) runs in the isolated USD Exchange environment"
        ),
        tier=Tier.CAPABILITY,
        features=(_f("urdf_usd_converter", "Converter", "a URDF becomes a USD stage with no app in the path"),),
    ),
    Pin(
        dist="mujoco-usd-converter",
        environment="model-converters",
        imports=("mujoco_usd_converter",),
        source=ANY,
        why=(
            "the same call for an MJCF, isolated from the simulation interpreter because its USD Exchange "
            "wheel bundles its own pxr binaries"
        ),
        tier=Tier.CAPABILITY,
        features=(_f("mujoco_usd_converter", "Converter", "an MJCF becomes a USD stage with no app in the path"),),
    ),
    Pin(
        dist="h5py",
        imports=("h5py",),
        specifier=">=3.16.0",
        source=STACK,
        why=(
            "the checkout's isaaclab_rl and isaaclab_mimic packages both declare h5py>=3.16.0; this framework's HDF5 "
            "writer is the other half of the same format"
        ),
        tier=Tier.CAPABILITY,
        features=(
            _f("h5py", "File", "an episode file is one HDF5 file"),
            _f("h5py", "AttributeManager", "the manifest is written as an attribute"),
        ),
    ),
    Pin(
        dist="pyarrow",
        imports=("pyarrow", "pyarrow.parquet"),
        specifier="==23.0.1",
        source=STACK,
        why="isaaclab_visualizers[rerun] pins pyarrow==23.0.1 exactly; the LeRobot copy writes parquet",
        carried="isaaclab_visualizers",
        carried_extra="all",
        tier=Tier.CAPABILITY,
        features=(
            _f("pyarrow", "table", "the episode table"),
            _f("pyarrow", "FixedSizeListArray", "a state or action row is a fixed-size list column"),
            _f("pyarrow.parquet", "write_table", "the file itself"),
            _f("pyarrow.parquet", "read_table", "reading a LeRobot dataset back"),
        ),
    ),
    Pin(
        dist="zarr",
        imports=("zarr",),
        specifier=">=3.1,<3.2",
        source=US,
        why=(
            "the store the zarr writer writes and the reader a training script reads. The floor is ours: the writer "
            "calls open_group and create_array(compressors=None), which is the 3.x API rather than Zarr v2's. The "
            "ceiling is not about zarr at all - isaaclab 6.1.18 requires typing_extensions==4.12.2 exactly, zarr 3.2.0 "
            "raises that floor to >=4.13 and 3.3.0 to >=4.14, so the newest zarr this stack can hold is the 3.1 line. "
            "Installing 3.4.0 here upgrades typing_extensions past isaaclab's pin and the closure check says so"
        ),
        tier=Tier.CAPABILITY,
        features=(
            _f("zarr", "open_group", "the store the manifest and the episodes are written to and read from"),
            _f("zarr", "Group.create_array", "an array is created with its chunks and no compressors"),
        ),
    ),
    Pin(
        dist="rerun-sdk",
        imports=("rerun",),
        specifier=">=0.29.0",
        source=STACK,
        why=(
            "isaaclab_visualizers[rerun] declares rerun-sdk>=0.29.0. The binding floor is the reader: the "
            "`rerun.experimental.RrdReader` this framework reads a recording with is the only Python way in"
        ),
        carried="isaaclab_visualizers",
        carried_extra="all",
        tier=Tier.CAPABILITY,
        features=(
            _f("rerun", "RecordingStream", "one stream per recording, rather than the process-wide one"),
            _f("rerun", "TextDocument", "the run's schema, written before any data"),
            _f("rerun", "Scalars", "one row per control step"),
            _f("rerun", "TextLog", "the episode events"),
            _f("rerun", "Image", "a raw frame"),
            _f("rerun", "EncodedImage", "a JPEG frame"),
            _f("rerun", "DepthImage", "a depth plane, with its metre scale"),
            _f("rerun.experimental", "RrdReader", "reading the file back: experimental, and the only way in"),
        ),
    ),
    Pin(
        dist="torchvision",
        imports=("torchvision",),
        specifier=">=0.25.0",
        source=STACK,
        why=(
            "isaaclab_tasks declares torchvision>=0.25.0, and torchvision is released in lockstep with torch: every "
            "build's own metadata pins the matching 'torch==', so a torchvision from the default index beside a torch "
            "from a CUDA one is a resolution that cannot hold. It carries the same wheel index torch does, for the same "
            "reason torch is a root: a carrier cannot pass an index down, and PyPI's torchvision is the CPU build"
        ),
        carried="isaaclab_tasks",
        index=TORCH_INDEX,
        tier=Tier.CAPABILITY,
        features=(
            _f("torchvision.models", "resnet18", "the default camera encoder"),
            _f("torchvision.models", "ResNet18_Weights", "the weights-enum API, not the old pretrained boolean"),
            _f("torchvision.models.feature_extraction", "create_feature_extractor", "the frozen body's features"),
        ),
    ),
    Pin(
        dist="timm",
        imports=("timm",),
        specifier=">=1.0.14",
        source=STACK,
        why="the checkout's isaaclab_contrib declares timm>=1.0.14; it is the encoder tier's other catalogue",
        tier=Tier.CAPABILITY,
        features=(
            _f("timm", "create_model", "any model in the catalogue, pretrained or random"),
            _f("timm.data", "resolve_model_data_config", "the model's own input size and statistics"),
        ),
    ),
    Pin(
        dist="imageio",
        imports=("imageio",),
        specifier=">=2.9",
        source=US,
        why=(
            "the v2 API module is what a video is written and read through; it exists from imageio 2.9, which makes "
            "the floor ours. The carriage is somebody else's: viser requires imageio<3.0.0,>=2.0.0 outright, and that "
            "range is the weaker of the two — the ordinary shape of a carried pin whose floor this framework sets"
        ),
        carried="viser",
        tier=Tier.CAPABILITY,
        features=(
            _f("imageio.v2", "get_writer", "a video is written frame by frame"),
            _f("imageio.v2", "mimsave", "a list of frames becomes a file"),
            _f("imageio.v2", "mimread", "a file becomes a list of frames, which is how a video is checked"),
        ),
    ),
    Pin(
        dist="imageio-ffmpeg",
        imports=("imageio_ffmpeg",),
        source=ANY,
        why=(
            "the ffmpeg binary `imageio` writes an mp4 through, and the reason this is declared although nothing "
            "imports it: the whole video line goes through `imageio.v2.get_writer`, which resolves its writer as a "
            "*plugin at call time* and has none without this package. So an environment built from this table can "
            "record a run and cannot save it — measured in one: 'ValueError: Could not find a backend to open "
            "`…wrist.mp4` with iomode `w?`' across the recording, export and video tools, 41 of the suite's 50 "
            "failures. imageio does not require it (its own extra does), which is exactly why it has to be named here"
        ),
        tier=Tier.CAPABILITY,
        features=(
            _f("imageio_ffmpeg", "get_ffmpeg_exe", "the binary an mp4 is encoded with"),
            _f("imageio_ffmpeg", "get_ffmpeg_version", "the encoder's own version, for a report"),
        ),
    ),
    Pin(
        dist="soundfile",
        imports=("soundfile",),
        source=ANY,
        why=(
            "the 48 kHz PCM WAV reader and writer used by the SonicBench physical acoustic batch renderer, the "
            "WorldSonus dubbing bridges, and the pbr_engine audio regression tests"
        ),
        tier=Tier.CAPABILITY,
        features=(
            _f("soundfile", "read", "reading reference and rendered PCM WAV files"),
            _f("soundfile", "write", "writing atomic 48 kHz PCM16 WAV outputs"),
            _f("soundfile", "SoundFile", "inspecting WAV headers and frame counts without full decoding"),
        ),
    ),
    Pin(
        dist="Pillow",
        imports=("PIL", "PIL.Image"),
        specifier=">=12.1.1",
        source=STACK,
        why="isaaclab declares pillow>=12.1.1, and this framework's JPEG frames and state renders are Pillow's",
        carried="isaaclab",
        tier=Tier.CAPABILITY,
        features=(
            _f("PIL.Image", "fromarray", "a frame becomes an image"),
            _f("PIL.Image", "new", "a panel is composed"),
            _f("PIL.Image", "open", "a stored JPEG is decoded"),
            _f("PIL.ImageDraw", "Draw", "the state renderer draws the scene"),
        ),
    ),
    Pin(
        dist="PyYAML",
        imports=("yaml",),
        source=ANY,
        why=(
            "the task config files are YAML. Only the loader machinery is used — a SafeLoader subclass, a constructor "
            "and the mapping tag — which is as old as the package, so no floor is declared"
        ),
        carried="timm",
        tier=Tier.CAPABILITY,
        features=(
            _f("yaml", "SafeLoader", "the loader a config file is read with, subclassed to refuse unknown keys"),
            _f("yaml", "load", "the read itself"),
            _f("yaml", "YAMLError", "a malformed file is named rather than traced"),
            _f("yaml", "resolver.BaseResolver.DEFAULT_MAPPING_TAG", "the tag the strict constructor is registered on"),
        ),
    ),
    Pin(
        dist="viser",
        imports=("viser",),
        specifier=">=1.0.16",
        source=STACK,
        why=(
            "isaaclab_visualizers[viser] declares viser>=1.0.16, and the 1.0 release renamed the server class: the "
            "feature probe is what pins that rename"
        ),
        carried="isaaclab_visualizers",
        carried_extra="all",
        tier=Tier.CAPABILITY,
        features=(_f("viser", "ViserServer", "the server a browser view attaches to, renamed from Vis in 1.0"),),
    ),
    Pin(
        dist="nvidia-curobo",
        imports=("curobo",),
        specifier=">=0.8",
        source=US,
        why=(
            "the planner. The distribution is `nvidia-curobo` — the name the vendored checkout's own pyproject.toml "
            "declares, and **not** a PyPI package: PyPI's `nvidia-curobo` is an unrelated 1 KB placeholder (0.1, "
            "January 2024) that must never be installed by name, so this pin is always an editable install of the "
            "checkout. 0.8 is the floor because the curated public modules below are its layout: 0.7 kept the same "
            "classes under curobo.types.*. The checkout is the newest cuRobo there is — measured, `main` at 78fd485, "
            "43 commits past the last tag v0.8.0 — and 'as new as possible' is therefore that tip, or whatever "
            "`git -C thrid-party/curobo pull --ff-only` brings. The *version compared is the module's own* because the "
            "declared one is decided by the build environment rather than by the checkout: measured on one clone, "
            "`uv pip install -e` (build isolation, which is what installs the setuptools_scm its "
            "`[build-system] requires` names) writes 0.8.0.post1.dev43, a `--no-build-isolation` build whose "
            "environment has setuptools but not that plugin writes the placeholder 0.0.0, and a `--depth 1` clone "
            "writes 0.0.post1.dev1. The module's `__version__` is derived from git at runtime, so it is right in all "
            "three, and a non-editable install reads the metadata anyway"
        ),
        tier=Tier.CAPABILITY,
        metadata_required=False,
        editable="thrid-party/curobo",
        clone="https://github.com/NVlabs/curobo.git",
        features=(
            _f("curobo.inverse_kinematics", "InverseKinematics", "the solver"),
            _f("curobo.inverse_kinematics", "InverseKinematicsCfg", "its config"),
            _f("curobo.kinematics", "Kinematics", "the kinematics model"),
            _f("curobo.kinematics", "KinematicsCfg", "its config"),
            _f("curobo.types", "JointState", "a joint configuration"),
            _f("curobo.types", "Pose", "a target pose"),
            _f("curobo.types", "GoalToolPose", "the goal the solver is given"),
            _f("curobo.content", "get_robot_path", "the shipped robot description"),
        ),
    ),
    Pin(
        dist="cuda-core",
        imports=("cuda",),
        specifier=">=0.7",
        source=DOC,
        why=(
            "cuRobo's CUDA kernel backend is a separate install from cuRobo itself; without it every solve raises "
            "'No curobo kernel backend available' while imports still succeed. The range is the README's recipe "
            "(docs/04-hardware §3). cuRobo does declare it — as cuda-core[cu12] or [cu13] behind an extra, "
            "and install_policy.machine_pin selects the family from the driver before probing, planning and "
            "checking. The declaration stores the cu13 template; cu12 machines use the cu12 extra instead"
        ),
        tier=Tier.CAPABILITY,
        extras=("cu13",),
        features=(
            _f("cuda.bindings.driver", "CUresult", "the driver binding the kernel backend loads through"),
            _f("cuda.core", "Program", "the runtime compilation the backend does"),
        ),
    ),
    Pin(
        dist="nvidia-cuda-runtime",
        imports=(),
        specifier=">=13",
        source=DOC,
        why=(
            "the CUDA runtime the backend compiles against, from the same README recipe; a resource rather than an "
            "import, which is why it has no feature probe and is checked by metadata alone. machine_pin projects "
            "this template to nvidia-cuda-runtime-cu12>=12,<13 on a CUDA 12 machine"
        ),
        tier=Tier.CAPABILITY,
    ),
)

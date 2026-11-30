# 01 Dependencies — the minimal set: what we declare, and what merely arrives

## 10. The minimal set: what we declare, and what merely arrives

The table has 41 pins; the question is which a machine that has nothing has to be *given*. Each pin records how it
arrives: `Pin.carried` names the distribution that already requires it and `Pin.carried_extra` the extra it is declared
under; a carried pin is *checked* exactly like any other while never being installed under its own name.

Measured against installed metadata, that splits the table in two - **22 roots**, **18 carried** - and the interpreter
is the forty-first pin, in neither list because nothing can install it. **The app is the second thing in neither
list**: `isaacsim` is a root, and it is a *route* rather than a package, because what a machine supplies for that path
is a standalone release the variable names and not something an installer puts in this environment (§11). The rendering
paths cross the split rather than following it: the `ovrtx` pair is a root and a carried pin, and which path a machine
is judged on is its own choice.

| | |
| --- | --- |
| **roots (22)** | `torch`, `isaaclab`, `isaaclab_newton[all]`, `isaaclab_ov[ovrtx]`, `isaaclab_physx`, `isaaclab_contrib`, `isaacsim[all,extscache]`, `isaaclab_experimental`, `isaaclab_assets`, `isaaclab_tasks`, `isaaclab_visualizers[all]`, `urdf-usd-converter`, `mujoco-usd-converter`, `h5py`, `zarr`, `timm`, `imageio-ffmpeg`, `nvidia-curobo`, `cuda-core[cu13]`, `nvidia-cuda-runtime`, `pytest-xdist`, `pytest-timeout` |
| **carried (18)** | `numpy`, `scipy`, `warp-lang`, `newton`, `mujoco`, `mujoco-warp`, `usd-core`, `usd-exchange`, `pyarrow`, `rerun-sdk`, `torchvision`, `imageio`, `Pillow`, `PyYAML`, `viser`, `packaging`, `pytest`, `ovrtx` |

- **The routes are read rather than assumed.** `isaaclab` declares `numpy`, `warp-lang`, `usd-core`, `Pillow`,
  `packaging`, `pytest` and `torch>=2.10` outright. `isaaclab_newton`'s *only* requirements are behind `all`, which is
  what reaches `newton[sim]==1.6.0` - in turn the only thing that reaches `mujoco` and `mujoco-warp`, two hops from a
  root. `isaaclab_visualizers[all]` brings `pyarrow`, `rerun-sdk` and `viser`, and `viser` declares `imageio` itself.
  `nvidia-curobo` declares `scipy>=1.7.0` in its base requirements, and `timm` declares `pyyaml`.
- **The RTX renderer's runtime is one hop behind an extra.** `isaaclab_ov[ovrtx]` declares `ovrtx>=0.3.0,<0.4.0`, which
  is why `ovrtx` is carried under that extra rather than named as a root of its own — and why both ends of its range are
  the stack's. It is the one pin whose PyPI artefact is a **stub**: 23 kB of sdist whose build backend fetches the
  platform wheel (1.2-2.0 GB, `win_amd64` among them) from `https://pypi.nvidia.com/`, so installing it needs that
  index reachable *at build time* as well as PyPI — **and named on the install**, which is what `Pin.extra_index` is for
  here. Measured: uving `-e "…isaaclab_ov[ovrtx]"` from PyPI alone builds the stub, the stub reads the driver to pick a
  wheel and reports `Driver version not found in nvidia-smi output` on driver 616.92, and the whole step dies. The flag
  is on **both** pins because steps are grouped by their index set, so `ovrtx` alone leaves the editable — and therefore
  the resolution that fetches it — in the default-index step. `ovstage`, the other half of that vendor's pair, is
  deliberately absent: it belongs to the ordinal-keyed API that ovrtx 0.4 introduced, and the pinned 0.3 line does not
  use it.
- **`torch` is a root although something else declares it**: `--index-url` applies to a whole uv invocation and no
  carrier can pass one down, so isaaclab's requirement would resolve to PyPI's default wheel, which sees no CUDA device
  at all. **`torchvision` is the same case one step further out** — PyPI's 0.29.0 requires `torch==2.14.0`, which cannot
  stand beside the cu128 line's `2.11.0+cu128` — so it carries the same index and the two are installed in one
  invocation, before the step whose carrier declares them: measured, in the other order the carrier settles for the CPU
  wheel and the CUDA step is a no-op that reports success (`OSL-VER-011`).
- **The CUDA line is the machine's, and the declaration names its floor.** PyTorch publishes a separate wheel set per
  CUDA line, and a line is not a tag on one set: resolved with `uv pip compile` against each index, `.../cu128` tops out
  at `torch 2.11.0+cu128` with `torchvision 0.26.0+cu128`, where `.../cu132` carries `2.14.0+cu132` with
  `0.29.0+cu132`. So `TORCH_INDEX` is the **floor** line, `cu128` - the oldest that serves both this box's sm_120
  device and the RTX 4090 test machine - and :func:`deps.pins.pin_index` is the one place a pin's index is decided: it
  answers the declaration's index for every pin but the one whose index is a CUDA line, where
  :func:`deps.pins.torch_index` names the newest declared line the machine's driver supports, never one below the floor.
  The plan's steps, the remedy a report prints and the command `--roots` prints all ask it, so the index a package is
  fetched from cannot differ between them. The driver is asked directly (`nvidia-smi`'s CUDA version, read by
  `deps.facts`), because on a box that has no `torch` yet there is nothing else to ask: a probe through `torch` is the
  thing an install is *for*.
- **`python tools/deps.py --roots` prints it**: the roots with what to install for each, the path each belongs to, the
  one clone command for the checkout whose root is the path it installs, the carried pins with their routes, the
  rendering paths themselves, and the commands **by index set** - one uv invocation per set, because `torch` cannot
  come from PyPI's. **The app is printed as a route instead of a command**, because there is no command for it: it is
  a release a person downloads and points a variable at, so it joins no index set and `--roots` ends with **two**
  commands on this box rather than three. It reads the declaration and probes nothing, so the index it prints is the
  floor: the line every supported machine can install, where the plan itself names the machine's line.
- **The vendored checkout's installer is a different route**
  (`source/isaaclab/isaaclab/cli/commands/install.py`): **15** editable submodules - its core set plus `mimic` and
  `teleop` - where this project names **9**; it pins `setuptools<82`, exports
  `PIP_EXTRA_INDEX_URL=https://pypi.nvidia.com` and `PIP_FIND_LINKS=https://py.mujoco.org/`, and installs
  `torch==2.14.0+cu132` and `torchvision==0.29.0+cu132` exactly from the cu132 index, where this set declares a range
  per pin. For the seven both install the result is identical: the same checkout directories; what differs is what else
  is present (`isaaclab_rl`, `isaaclab_contrib`, `isaaclab_physx[newton]`). Measured on this box: **15** editables
  present and `isaacsim` **not** - `isaaclab[all]` names `isaacsim[all,extscache]==6.0.1.0`, but `./isaaclab.sh -i all`
  installs it only under its explicit `isaacsim` token. This declaration reaches the same app by the same token: it is
  the `isaac_sim` path's only pin and nothing else in the table asks for it (§11).
- **A carried pin is repaired under its own name, not through its carrier**: measured with `uv pip install --dry-run`,
  naming `isaaclab_visualizers[all]` resolves **18** packages and would downgrade `mujoco` to **3.8.1** on the way
  past (`isaaclab_visualizers[all]` still declares `newton[sim]==1.2.1`, whose own range is the 3.8 line). The plan
  says where the package normally comes from.
- **The claim is audited in two halves, because only one is readable.** `carriage_violations` reads each carrier's own
  `Requires-Dist` and reports a claim it does not bear out, under `OSL-VER-002` and as a *warning*, with a remedy naming
  `deps/pins.py`. The carrier's *extra* cannot be read from metadata - no installer records which extras were requested -
  so `tests/deps/test_pin_roots.py` proves it by walking the closure over installed metadata.
- **`--upgrade` never asks for the interpreter**: `python` is an unrelated distribution on PyPI, so the plan must
  not name it. The version is still checked, by `OSL-VER-002`, because no installer on the machine owns it.
- **`extras` is the one mechanism for an extra**, and `install_argument` builds every requirement as
  `dist + extras + specifier`, so it cannot disagree with itself. Every requirement `isaaclab_newton` has is behind
  `all`, so `OSL-VER-003`'s remedy is `uv pip install -e "<path>[all]"` rather than `"<path>"`, which installs no Newton
  at all; the bracket is quoted because `[all]` is a glob to a POSIX shell.
- **Which rendering path a machine installs for is a separate question**, and it is §11's: two of these pins are the
  runtime of one RTX backend each, they are alternatives rather than layers, and a path nobody chose is not judged.


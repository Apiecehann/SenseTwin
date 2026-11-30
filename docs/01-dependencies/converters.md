# 01 Dependencies — isolated model converters

## 16. Model conversion and the OpenUSD binary boundary

The project compatibility profile uses `usd-core>=25.11,<26`, as IsaacLab declares.
URDF and MJCF conversion use `usd-exchange>=2.2.2,<3` and its bundled OpenUSD in
a separate uv environment at `<active-venv>/model-converters`. This directory is
part of the disposable virtual environment; it is not a second source checkout.

The distributions cannot share an interpreter: both own `pxr` native modules,
and their binary interfaces differ. Package metadata alone cannot prove which
implementation is actually imported. The dependency probe checks the main
`Usd.GetVersion()` against the installed `usd-core` version and rejects a second
`usd-exchange` provider in that environment. NVIDIA documents the same boundary
in its [deployment guide](https://docs.omniverse.nvidia.com/usd/code-docs/usd-exchange-sdk/2.3.0/docs/deployments.html).

`Pin.environment` names the conversion environment for the two converter
distributions and `usd-exchange`. The ordinary dependency installer creates it
with uv and installs their declared requirements there. The environment also
contains `packaging`, used by its dependency verifier. No activation or custom
environment variable is required.

The pinned IsaacLab source declares **both** USD distributions on x86 (its
`SUPPORTED_ARCHS_ARM` marker includes x86). That upstream metadata cannot be
satisfied with these public wheels without conflicting file ownership. The
project therefore applies `deps/excludes.txt` to simulation installs only,
excluding `usd-exchange`; the converters remain fully installed in their worker.
IsaacLab, its Newton backend and experimental package do not import `usdex`
in the reviewed source. This is a project compatibility exception, not a claim
that all upstream requirements are met. The checker reports IsaacLab
missing `usd-exchange` as an explicit consistency warning; `--strict` rejects it.
Do not install Exchange into the simulation interpreter to silence that warning.
Missing declared runtime packages remain installation failures.

Existing mixed installations migrate by
uninstalling the three conversion distributions from the simulation environment
and reinstalling `usd-core`, because uninstalling a shared owner removes files
that the remaining distribution also needs. Known mixed installations defer native
imports until this repair completes, so an ABI abort cannot prevent planning it.

`deps/converter_env.py` owns discovery and process invocation;
`deps/converter_worker.py` imports the converters only inside their environment.
The probe reads actual metadata, imports, declared attributes, and dependency
consistency there. Missing packages, worker crashes and malformed responses are
reported as unavailable capabilities, never accepted from the main environment.

`deps.models.convert_model` and `converter_for` retain their interfaces.
The converter proxy sends source and output paths to the worker and receives the
root USD path, and reconstructs its public `Sdf.AssetPath` result using the main
USD provider. Only files and JSON cross the process boundary; USD Python objects
never do. The worker drops inherited Python import overrides and
`PXR_PLUGINPATH_NAME`, because OVRTX can register its simulation USD plugins there.
The resulting stage is read by the simulation environment's OpenUSD.
A worker failure includes its actual error in `ModelConversionError`.

`tests/deps/test_model_conversion.py` verifies a two-link URDF and a textured
MJCF by reading their articulation, joint and texture output in the main process.
`tests/integration/test_model_file_spawn.py` verifies that the same converted
models actually import into Newton with bodies, joints, texture and UVs. Its
required-converter guard probes the worker and fails on unavailability rather
than skipping because native converter packages are absent from simulation.
`tests/deps/test_converter_environment.py` checks environment routing, native
provider conflicts, migration ordering and worker failures.

The simulation environment also explicitly installs `newton-usd-schemas>=0.5.0`.
Newton 1.6 declares this under its broad `importers` extra and requires it when
`ModelBuilder.add_usd` loads the robot. The project names this package directly
as a root because IsaacLab requests only `newton[sim]`, and the worker's schema
package does not make the plugin available to simulation. Its real import is
checked in the simulation interpreter. This selects the USD prerequisite without
installing every optional importer (such as Open3D) or adding another USD provider.

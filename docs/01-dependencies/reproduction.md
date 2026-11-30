# 01 Dependencies — reproducing the validated environment

## 15. Exact versions for a validated Linux run

The Linux/Python 3.12/CUDA 12.8 reproduction path supplies exact package
constraints to the existing installer. Simulation and isolated converters have
separate sheets because their typing-extensions versions differ. These constrain
resolution; optional packages are not installed merely because they appear in a
sheet. Fixed source archives remain declared in source_pins.py.

The tested installer is uv 0.12.21. From the repository root, in a new virtual environment:

```bash
uv venv --python 3.12.14
uv pip install packaging==26.3
uv run python tools/deps.py --renderers none --constraints deps/validated-linux-cu128.txt --converter-constraints deps/validated-converters.txt
uv run python tools/deps.py --check --renderers none --constraints deps/validated-linux-cu128.txt --converter-constraints deps/validated-converters.txt
```

A post-install fresh-process check rejects drift among installed constrained
packages. An existing environment with different versions is reported, not
silently certified as equivalent. Source revisions and checksums are verified
by the same installer as the unconstrained path.

The two sheets are a platform-specific version profile, not a universal uv
project lock or a wheel-content hash lock. The validated route uses the existing
PyTorch CUDA 12.8 index and NVIDIA package index. Other operating systems and
CUDA families need their own validation. Changing a declared dependency requires
regenerating and validating the applicable sheet.

The constraints mechanism follows [uv's documented constraints semantics](https://docs.astral.sh/uv/pip/compile/#adding-constraints).

The CUDA profile uses uv's explicit `--torch-backend cu128` binding.
Generic transitive dependencies remain on the default PyPI index; the PyTorch
wheel server is not used as a replacement for PyPI. This matters when a pinned
package version, such as filelock, is absent from PyTorch's partial mirror.

On machines with a small system disk, set uv's optional `UV_CACHE_DIR` to a
cache directory on the data volume before installation. CUDA wheels need several
gigabytes of download and extraction space. This does not change package versions.

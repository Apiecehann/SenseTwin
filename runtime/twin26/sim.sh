#!/usr/bin/env bash
export TWIN26_HOME=${TWIN26_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export TWIN26_SIM_VENV=${TWIN26_SIM_VENV:-$TWIN26_HOME/assets/python/sim}
test -x "$TWIN26_SIM_VENV/bin/python" || { echo 'Set TWIN26_SIM_VENV' >&2; return 1; }
export PATH="$TWIN26_SIM_VENV/bin:$PATH" VIRTUAL_ENV="$TWIN26_SIM_VENV"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PXR_WORK_THREAD_LIMIT=1 NODEVICE_SELECT=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 SENSETWIN_T06_V11=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TWIN26_WORK=${TWIN26_WORK:-$TWIN26_HOME/work}
export XDG_RUNTIME_DIR="$TWIN26_WORK/xdg" TMPDIR="$TWIN26_WORK/tmp" XDG_CACHE_HOME="$TWIN26_WORK/cache"
export TMP="$TMPDIR" TEMP="$TMPDIR" WARP_CACHE_PATH="$XDG_CACHE_HOME/warp" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
mkdir -p "$XDG_RUNTIME_DIR" "$TMPDIR" "$XDG_CACHE_HOME"
chmod 700 "$XDG_RUNTIME_DIR"
graphics="$TWIN26_HOME/assets/graphics/usr"
export LD_LIBRARY_PATH="$graphics/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="$graphics/share/vulkan/icd.d/nvidia_icd.json"
export VK_DRIVER_FILES="$VK_ICD_FILENAMES"
export __EGL_VENDOR_LIBRARY_FILENAMES="$graphics/share/glvnd/egl_vendor.d/10_nvidia.json"
export MINI_TRACK_ROOT="$TWIN26_HOME/assets/mini"
export H="$MINI_TRACK_ROOT/src/scripts/twin26_native/tactile"
export UNIVTAC_ROOT="$MINI_TRACK_ROOT/refs/source" FOTS="$MINI_TRACK_ROOT/refs/FOTS-FOTS-mujoco.py"
export SENSETWIN_OPTICS_ROOT="$MINI_TRACK_ROOT/refs/optics" SENSETWIN_FR3_MINI=1

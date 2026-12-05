#!/usr/bin/env bash
# An isolated Isaac process; policy servers stay in their model environments.
set -euo pipefail
civi_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
forcebench_root="${civi_root}/third_party/forcebench"
sim_python="${forcebench_root}/.venv-sim/bin/python"
if [[ ! -x "${sim_python}" ]]; then
    echo "Missing simulator Python: ${sim_python}" >&2
    exit 1
fi
export FORCEBENCH_SIM_PYTHON="${sim_python}"
export FORCEBENCH_ASSET_DIR="${FORCEBENCH_ASSET_DIR:-${forcebench_root}/.local/assets}"
export FORCEBENCH_DATA_ROOT="${civi_root}/outputs/forcebench/data"
export FORCEBENCH_SCRATCH_ROOT="${civi_root}/outputs/forcebench/scratch"
export FORCEBENCH_ARCHIVE_ROOT="${civi_root}/outputs/forcebench/archive"
export FORCEBENCH_IMAGE_TRANSPORT=raw
export FORCEBENCH_WEBSOCKET_COMPRESSION=none
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
# Do not inherit LIBERO/Robosuite/OpenPI modules through PYTHONPATH.
export PYTHONPATH="${forcebench_root}:${civi_root}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4
# Batch evaluation renders camera sensors offscreen. A desktop DISPLAY inherited
# from the user service can make Kit initialize an incompatible GLX context.
if [[ "${FORCEBENCH_GUI:-0}" != "1" ]]; then
    unset DISPLAY WAYLAND_DISPLAY XAUTHORITY
fi
# Keep the caller's visibility so --device cuda:N also selects physical GPU N
# for Isaac Sim's renderer on a multi-GPU host.
cd "${forcebench_root}"
exec "${sim_python}" "$@"

#!/usr/bin/env bash
# Reproduce the isolated simulator installation. Never installs into fdp/OpenPI.
set -euo pipefail
civi_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
forcebench_root="${civi_root}/third_party/forcebench"
source_revision=31acf7353d2f723985e6576a5708f67a81707d61
if [[ ! -d "${forcebench_root}/.git" ]]; then
    git clone https://github.com/forcebench-platform/ForceBench.git "${forcebench_root}"
    git -C "${forcebench_root}" checkout --detach "${source_revision}"
fi
[[ "$(git -C "${forcebench_root}" rev-parse HEAD)" == "${source_revision}" ]] || {
    echo "ForceBench revision differs; existing checkout preserved." >&2
    exit 1
}
sim_python="${forcebench_root}/.venv-sim/bin/python"
if [[ ! -x "${sim_python}" ]]; then
    "${FORCEBENCH_PYTHON312:-python3.12}" -m venv "${forcebench_root}/.venv-sim"
fi
"${sim_python}" -m pip install --upgrade pip
"${sim_python}" -m pip install \
    --extra-index-url https://pypi.nvidia.com \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r "${civi_root}/tools/forcebench/requirements-sim.txt"
"${sim_python}" -m pip install --no-deps -e "${forcebench_root}"
"${sim_python}" -m pip check
mkdir -p "${forcebench_root}/.local"
"${sim_python}" -m pip freeze > "${forcebench_root}/.local/requirements-installed.txt"
"${sim_python}" "${forcebench_root}/tools/download_weight_sort_assets.py" \
    --source-dir "${forcebench_root}/.local/external-assets" --workers 4
"${civi_root}/tools/forcebench/sim.sh" tools/prepare_assets.py \
    --source-dir "${forcebench_root}/.local/external-assets" \
    --asset-dir "${forcebench_root}/.local/assets" --task weight_sort \
    > "${forcebench_root}/.local/asset-preparation.json"
"${civi_root}/tools/forcebench/sim.sh" -m forcebench doctor --task weight_sort

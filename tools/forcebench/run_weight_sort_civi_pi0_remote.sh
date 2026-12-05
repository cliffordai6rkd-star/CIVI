#!/usr/bin/env bash
set -euo pipefail
run=/home/djhpc/civi_forcebench_weight_sort_20261202
python_bin=/home/djhpc/miniconda3/envs/forcevla/bin/python
# The parent DP queue adds a Python 3.10 PyAV overlay. OpenPI uses Python 3.11
# and must load its own environment's extension modules.
unset PYTHONPATH
while ! test -f "$run/rendered_ready" || ! test -f "$run/hdf5/episode_000199.h5"; do sleep 20; done
# The parent queue owns GPU 0; reserve GPU 1 until training exits.
exec 8>"$run/experiments_8/gpu1.lock"
flock 8
while ! test -f "$run/pi0/complete.json"; do
  if ! systemctl --user is-active --quiet civi-forcebench-weight-pi0.service \
      && ! systemctl --user is-active --quiet civi-forcebench-weight-pi0-4gpu.service \
      && ! systemctl --user is-active --quiet civi-forcebench-weight-pi0-fallback.service; then
    echo 'Baseline is not running and has no completion record' >&2
    exit 1
  fi
  sleep 20
done
mkdir -p "$run/civi_pi0"
cp "$(dirname "$0")/train_weight_sort_pi0.py" "$run/civi_pi0/train_weight_sort_pi0.py"
cp "$(dirname "$0")/prepare_weight_sort_pi0.py" "$run/civi_pi0/prepare_weight_sort_pi0.py"
export CIVI_RENDERED_RGB="$run/rendered/fullpatch_rgb.pt"
export CUDA_VISIBLE_DEVICES=0,1
export PI0_FSDP_DEVICES=2
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export OMP_NUM_THREADS=2
"$python_bin" -u "$run/civi_pi0/prepare_weight_sort_pi0.py"
"$python_bin" -u "$run/civi_pi0/train_weight_sort_pi0.py" --verify-data
exec "$python_bin" -u "$run/civi_pi0/train_weight_sort_pi0.py"

#!/bin/bash
set -euo pipefail
export TMPDIR=/scratch/wz2999/experiments/hres_network_smoke/tmp
export PIP_CACHE_DIR=/scratch/wz2999/experiments/hres_network_smoke/pip-cache
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"
ENV=/scratch/wz2999/envs/qhflow-hres-cpu
PY=/ext3/miniforge3/envs/srt/bin/python
if [ ! -x "$ENV/bin/python" ]; then "$PY" -m venv "$ENV"; fi
"$ENV/bin/python" -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
"$ENV/bin/python" -m pip install 'fairchem-core==2.6.0' 'e3nn==0.5.1' 'torch-geometric==2.6.1' 'pyscf==2.8.0' rich pytest
"$ENV/bin/python" -m pip install --only-binary=:all: torch-scatter torch-cluster -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
"$ENV/bin/python" -m pip check
"$ENV/bin/python" -m pip freeze > /scratch/wz2999/experiments/hres_network_smoke/environment.freeze.txt
printf 'ENVIRONMENT_SETUP_PASSED\n'

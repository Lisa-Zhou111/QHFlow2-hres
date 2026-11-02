#!/bin/bash
set -euo pipefail
export TMPDIR=/scratch/wz2999/experiments/hres_md10ps_h200/tmp
export PIP_CACHE_DIR=/scratch/wz2999/experiments/hres_md10ps_h200/pip-cache
GPU_ENV=/scratch/wz2999/envs/qhflow-hres-cu124
if [ ! -d "$GPU_ENV" ]; then cp -a /scratch/wz2999/envs/qhflow-hres-cpu "$GPU_ENV"; fi
"$GPU_ENV/bin/python" -m pip install --upgrade 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
"$GPU_ENV/bin/python" -m pip install --no-index --force-reinstall --no-deps torch-scatter torch-cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
"$GPU_ENV/bin/python" -m pip check
"$GPU_ENV/bin/python" -m pip freeze > /scratch/wz2999/experiments/hres_md10ps_h200/environment.freeze.txt
"$GPU_ENV/bin/python" -c 'import torch; assert torch.version.cuda == "12.4"; print(torch.__version__)'

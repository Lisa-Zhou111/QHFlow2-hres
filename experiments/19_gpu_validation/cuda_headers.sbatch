#!/bin/bash
#SBATCH --job-name=gpu4pyscf_setup
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=cs
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/wz2999/experiments/extrapolation_gpu_validation/setup_%j.out
#SBATCH --error=/scratch/wz2999/experiments/extrapolation_gpu_validation/setup_%j.err
set -euo pipefail
singularity exec --cleanenv --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib --overlay /scratch/wz2999/srdft/overlay/envdir:ro --bind /scratch /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif bash -c '
set -euo pipefail
ENV_DIR=/scratch/wz2999/envs/extrapolation-gpu-validation
if [ ! -x "$ENV_DIR/bin/python" ]; then /scratch/wz2999/envs/qhflow-hres-cpu/bin/python -m venv "$ENV_DIR"; fi
CUPY_VERSION=$("$ENV_DIR/bin/python" -c "from importlib.metadata import version; print(version(\"cupy-cuda12x\"))")
"$ENV_DIR/bin/python" -m pip install "cupy-cuda12x[ctk]==$CUPY_VERSION"
"$ENV_DIR/bin/python" -m pip check
"$ENV_DIR/bin/python" -m pip freeze > /scratch/wz2999/experiments/extrapolation_gpu_validation/environment.txt
'

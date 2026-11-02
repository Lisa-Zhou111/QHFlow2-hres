#!/bin/bash
#SBATCH --job-name=poly4_vs_5_same_gpu
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=h200_public
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/wz2999/experiments/poly4_vs_5_same_gpu/%j.out
#SBATCH --error=/scratch/wz2999/experiments/poly4_vs_5_same_gpu/%j.err
set -euo pipefail
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=3
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/hres_md10ps_h200/tmp
HERE=/home/wz2999/projects/QHFlow2-hres/experiments/21_poly4_vs_5_same_gpu
python_in_container() {
  srun --cpu-bind=cores singularity exec --nv --cleanenv \
    --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR" \
    --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
    --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
    /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
    /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python "$@"
}
python_in_container "$HERE/run.py" --end 300 --output /scratch/wz2999/experiments/poly4_vs_5_same_gpu --baseline /scratch/wz2999/experiments/hres_md10ps_h200/baseline
python_in_container "$HERE/summarize.py"

#!/bin/bash
#SBATCH --job-name=poly_H_order_gpu
#SBATCH --requeue
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=h200_public
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=1-8
#SBATCH --output=/scratch/wz2999/experiments/extrapolation_order_gpu8/%A_%a.out
#SBATCH --error=/scratch/wz2999/experiments/extrapolation_order_gpu8/%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=3
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/hres_md10ps_h200/tmp
mkdir -p /scratch/wz2999/experiments/extrapolation_order_gpu8/order_${SLURM_ARRAY_TASK_ID}
srun --cpu-bind=cores singularity exec --nv --cleanenv \
  --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR" \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python \
  /home/wz2999/projects/QHFlow2-hres/experiments/20_extrapolation_order_gpu8/run.py \
  --order "$SLURM_ARRAY_TASK_ID" \
  --end 300 \
  --output "/scratch/wz2999/experiments/extrapolation_order_gpu8/order_${SLURM_ARRAY_TASK_ID}" \
  --baseline /scratch/wz2999/experiments/hres_md10ps_h200/baseline

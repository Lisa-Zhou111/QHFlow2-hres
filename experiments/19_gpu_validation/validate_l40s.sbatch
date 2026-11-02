#!/bin/bash
#SBATCH --job-name=gpu_compare
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/wz2999/experiments/extrapolation_gpu_validation/%j.out
#SBATCH --error=/scratch/wz2999/experiments/extrapolation_gpu_validation/%j.err
set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/hres_md10ps_h200/tmp
singularity exec --nv --cleanenv \
  --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK",MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK",OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK",SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK",SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR" \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python \
  /home/wz2999/projects/QHFlow2-hres/experiments/19_gpu_validation/validate_l40s.py

#!/bin/bash
#SBATCH --job-name=poly_H_order_gpu_summary
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=cs
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/wz2999/experiments/extrapolation_order_gpu8/%j_summary.out
#SBATCH --error=/scratch/wz2999/experiments/extrapolation_order_gpu8/%j_summary.err
set -euo pipefail
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/hres_md10ps_h200/tmp
singularity exec --cleanenv \
  --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR",SLURM_JOB_ID="$SLURM_JOB_ID" \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python \
  /home/wz2999/projects/QHFlow2-hres/experiments/20_extrapolation_order_gpu8/summarize.py

#!/bin/bash
#SBATCH --job-name=hres_md_baseline
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=/scratch/wz2999/experiments/hres_md_baseline/%j.out
#SBATCH --error=/scratch/wz2999/experiments/hres_md_baseline/%j.err
set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/hres_md_baseline/tmp
singularity exec --cleanenv \
  --env OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK",MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK",OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK",SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK",SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR" \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/qhflow-hres-cpu/bin/python \
  /home/wz2999/projects/QHFlow2-hres/experiments/07_md_baseline/summarize.py \
  --output "/scratch/wz2999/experiments/hres_md_baseline/$SLURM_JOB_ID" --coarse /scratch/wz2999/experiments/hres_md_baseline/18683868/0 --fine /scratch/wz2999/experiments/hres_md_baseline/18683868/1 --comparison /scratch/wz2999/experiments/hres_md_baseline/18683923

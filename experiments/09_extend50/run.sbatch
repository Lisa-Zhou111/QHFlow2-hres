#!/bin/bash
#SBATCH --job-name=hres_extend50
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/wz2999/experiments/hres_extend50/%A_%a.out
#SBATCH --error=/scratch/wz2999/experiments/hres_extend50/%A_%a.err
#SBATCH --array=0-3
set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/hres_extend50/tmp
singularity exec --cleanenv \
  --env OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK",MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK",OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK",SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK",SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR" \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/qhflow-hres-cpu/bin/python \
  /home/wz2999/projects/QHFlow2-hres/experiments/09_extend50/run.py \
  --output "/scratch/wz2999/experiments/hres_extend50/$SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID" --arm "$SLURM_ARRAY_TASK_ID" \
  --baseline /scratch/wz2999/experiments/hres_extend50/18724677

#!/bin/bash
#SBATCH --job-name=hres_diagnostics
#SBATCH --requeue
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=cs
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/wz2999/experiments/hres_diagnostics/%A_%a.out
#SBATCH --error=/scratch/wz2999/experiments/hres_diagnostics/%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/hres_diagnostics/tmp
singularity exec --cleanenv \
  --env OMP_NUM_THREADS=4,MKL_NUM_THREADS=4,OPENBLAS_NUM_THREADS=4,SLURM_CPUS_PER_TASK=4,SLURM_JOB_ID="$SLURM_JOB_ID",SLURM_ARRAY_TASK_ID="$SLURM_ARRAY_TASK_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR" \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/qhflow-hres-cpu/bin/python \
  /home/wz2999/projects/QHFlow2-hres/experiments/12_baselines_diagnostics/array_worker.py "$@"

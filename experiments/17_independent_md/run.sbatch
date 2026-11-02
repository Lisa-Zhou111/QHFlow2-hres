#!/bin/bash
#SBATCH --job-name=independent_MD
#SBATCH --requeue
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=cs
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/wz2999/experiments/independent_md_300/%A_%a.out
#SBATCH --error=/scratch/wz2999/experiments/independent_md_300/%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=3
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/ablation/tmp
ARMS=(D E)
srun --cpu-bind=cores singularity exec --cleanenv \
  --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR" \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/qhflow-hres-cpu/bin/python \
  /home/wz2999/projects/QHFlow2-hres/experiments/17_independent_md/run.py --arm "${ARMS[$SLURM_ARRAY_TASK_ID]}" --end "$1"

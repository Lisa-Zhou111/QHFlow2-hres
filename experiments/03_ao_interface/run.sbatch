#!/bin/bash
#SBATCH --job-name=hres_ao_interface
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/wz2999/experiments/hres_ao_interface/%j.out
#SBATCH --error=/scratch/wz2999/experiments/hres_ao_interface/%j.err
set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONNOUSERSITE=1
singularity exec --cleanenv \
  --env OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK",MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK",OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK",SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK",SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1 \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /ext3/miniforge3/envs/srt/bin/python \
  /home/wz2999/projects/QHFlow2-hres/experiments/03_ao_interface/validate_layout.py \
  --output "/scratch/wz2999/experiments/hres_ao_interface/$SLURM_JOB_ID"

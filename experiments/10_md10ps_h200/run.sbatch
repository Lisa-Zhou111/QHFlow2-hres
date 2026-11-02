#!/bin/bash
#SBATCH --job-name=hres10ps_h200
#SBATCH --requeue
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=h200_tandon
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --output=/scratch/wz2999/experiments/hres_md10ps_h200/%j.out
#SBATCH --error=/scratch/wz2999/experiments/hres_md10ps_h200/%j.err
set -euo pipefail
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=3
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/hres_md10ps_h200/tmp
singularity exec --nv --cleanenv \
  --env OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR" \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/qhflow-hres-cu124/bin/python \
  /home/wz2999/projects/QHFlow2-hres/experiments/10_md10ps_h200/supervise.py --root /scratch/wz2999/experiments/hres_md10ps_h200 --end "$1"

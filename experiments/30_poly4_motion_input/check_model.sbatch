#!/bin/bash
#SBATCH --job-name=motion_check
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/wz2999/experiments/poly4_motion_input/check_%j.out
singularity exec --cleanenv --env PYTHONNOUSERSITE=1,OMP_NUM_THREADS=3 \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python /home/wz2999/projects/QHFlow2-hres/experiments/30_poly4_motion_input/check_model.py

#!/bin/bash
#SBATCH --job-name=so2_pilot
#SBATCH --open-mode=append
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=l40s_public
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/wz2999/experiments/second_order_2/%j.out
#SBATCH --error=/scratch/wz2999/experiments/second_order_2/%j.err
# Experiment 47: GDM, ARH, Newton-CG, Newton-AH (tuned), ADIIS/EDIIS+CDIIS vs AURORA / kry1 / CDIIS.
# Pilot 1: frames 7-50 (default). Pilot 2 (L-BFGS ablation, A-preconditioned Newton-CG/AH, GDM/ARH + kry1):
#   END=50 TAG=pilot2 GROUP=pilot-50-second-order-2b ARMS=pilot2
# Full run: END=300 TAG=v1 GROUP=replay-300-second-order-2 ARMS=full (submitted with --time=16:00:00).
set -uo pipefail
END=${END:-50}; TAG=${TAG:-pilot}; GROUP=${GROUP:-pilot-50-second-order-2}
S=/scratch/wz2999/experiments; HERE=/home/wz2999/projects/QHFlow2-hres/experiments/47_second_order_optimizers
OUT=${OUTPUT:-$S/second_order_2/$TAG}; mkdir -p "$OUT"; WANDB_MODE=${WANDB_MODE:-online}
export PYTHONNOUSERSITE=1 TMPDIR=$S/hres_md10ps_h200/tmp
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 60 > "$OUT/gpu_util_${SLURM_JOB_ID}.csv" &
MONITOR=$!
singularity exec --nv --cleanenv \
  --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR",WANDB_MODE="$WANDB_MODE",SHARED_GPU_PROCESSES=1 \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python "$HERE/run.py" --end "$END" --output "$OUT" --tag "$TAG" --group "$GROUP" ${ARMS:+--arms "$ARMS"} \
  --baseline $S/hres_md10ps_h200/baseline
rc=$?
kill $MONITOR 2>/dev/null
exit $rc

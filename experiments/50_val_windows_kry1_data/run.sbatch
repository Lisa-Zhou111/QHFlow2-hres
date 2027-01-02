#!/bin/bash
#SBATCH --job-name=kry1_val
#SBATCH --open-mode=append
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=l40s_public
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/wz2999/experiments/hpd_aurora_kry1_val/%j.out
#SBATCH --error=/scratch/wz2999/experiments/hpd_aurora_kry1_val/%j.err
# Experiment 50: experiment 45 (AURORA and AURORA + kry1, hpd online start, per-frame kry1 dataset) on the 5 validation
# windows after frame 5500 (5501-5560, 6401-6460, 7301-7360, 8201-8260, 9101-9160). Resumes from the frames done.
set -uo pipefail
S=/scratch/wz2999/experiments; HERE=/home/wz2999/projects/QHFlow2-hres/experiments/50_val_windows_kry1_data
OUT=${OUTPUT:-$S/hpd_aurora_kry1_val}; mkdir -p "$OUT"; WANDB_MODE=${WANDB_MODE:-online}
export PYTHONNOUSERSITE=1 TMPDIR=$S/hres_md10ps_h200/tmp
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 60 > "$OUT/gpu_util_${SLURM_JOB_ID}.csv" &
MONITOR=$!
singularity exec --nv --cleanenv \
  --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR",WANDB_MODE="$WANDB_MODE",SHARED_GPU_PROCESSES=1 \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python "$HERE/run.py" --output "$OUT" \
  --baseline $S/hres_md10ps_h200/baseline
rc=$?
kill $MONITOR 2>/dev/null
exit $rc

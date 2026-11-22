#!/bin/bash
#SBATCH --job-name=p4_l40s_solo
#SBATCH --open-mode=append
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=l40s_public
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/wz2999/experiments/long_10k_packed/solo_%x_%j.out
#SBATCH --error=/scratch/wz2999/experiments/long_10k_packed/solo_%x_%j.err
# One replay process alone on one L40S. Choose it with RUN=poly4_pair|batch4|batch6.
# OUTROOT selects where the run directories live (real runs by default; a test passes a copy and WANDB_MODE=disabled).
# Rerunning resumes from latest.pt in OUTROOT; a finished run exits after a short warm-up.
set -uo pipefail
: "${RUN:?set RUN=poly4_pair|batch4|batch6}"
END=${END:-10000}
S=/scratch/wz2999/experiments; E=/home/wz2999/projects/QHFlow2-hres/experiments
OUTROOT=${OUTROOT:-$S}; WANDB_MODE=${WANDB_MODE:-online}
LOG=$S/long_10k_packed/solo_logs; mkdir -p "$LOG"
export PYTHONNOUSERSITE=1 TMPDIR=$S/hres_md10ps_h200/tmp
case $RUN in
  poly4_pair) SCRIPT=22_poly4_d_loss/run.py; OUT=poly4_d_loss; EXTRA=(--arms poly4,poly4_h_d_loss) ;;
  batch4) SCRIPT=23_poly4_d_loss_batch4/run.py; OUT=poly4_d_loss_batch4; EXTRA=(--arms batch4_recent) ;;
  batch6) SCRIPT=25_poly4_d_loss_batch6/run.py; OUT=poly4_d_loss_batch6; EXTRA=() ;;
  *) echo "unknown RUN=$RUN"; exit 2 ;;
esac
TAG=${SLURM_JOB_ID}_${RUN}
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 60 > "$LOG/gpu_util_${TAG}.csv" &
MONITOR=$!
echo "RUN=$RUN OUTROOT=$OUTROOT WANDB_MODE=$WANDB_MODE END=$END"
singularity exec --nv --cleanenv \
  --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR",WANDB_MODE="$WANDB_MODE",SHARED_GPU_PROCESSES=1 \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python "$E/$SCRIPT" --end "$END" --output "$OUTROOT/$OUT" \
  --baseline $S/hres_md10ps_h200/baseline "${EXTRA[@]}" > "$LOG/${TAG}.out" 2> "$LOG/${TAG}.err"
rc=$?
kill $MONITOR 2>/dev/null
echo "PROCESS $RUN exit $rc"
exit $rc

#!/bin/bash
#SBATCH --job-name=poly4_b4_1step
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=h200_public
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/wz2999/experiments/poly4_d_loss_batch4_1step/%j.out
#SBATCH --error=/scratch/wz2999/experiments/poly4_d_loss_batch4_1step/%j.err
# Smoke test: sbatch --export=ALL,END=6,OUTPUT=/scratch/wz2999/experiments/poly4_d_loss_batch4_1step/smoke,WANDB_MODE=disabled run.sbatch
set -euo pipefail
END=${END:-300}
OUTPUT=${OUTPUT:-/scratch/wz2999/experiments/poly4_d_loss_batch4_1step}
WANDB_MODE=${WANDB_MODE:-online}
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=3
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/wz2999/experiments/hres_md10ps_h200/tmp
HERE=/home/wz2999/projects/QHFlow2-hres/experiments/24_poly4_d_loss_batch4_1step
python_in_container() {
  srun --cpu-bind=cores singularity exec --nv --cleanenv \
    --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR",WANDB_MODE="$WANDB_MODE" \
    --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
    --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
    /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
    /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python "$@"
}
python_in_container "$HERE/run.py" --end "$END" --output "$OUTPUT" --baseline /scratch/wz2999/experiments/hres_md10ps_h200/baseline
if [ "$END" = "300" ]; then
  python_in_container "$HERE/summarize.py"
fi

#!/bin/bash
#SBATCH --job-name=p4_diis_base
#SBATCH --open-mode=append
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=l40s_public
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=07:00:00
#SBATCH --output=/scratch/wz2999/experiments/poly4_diis_baselines/%j.out
#SBATCH --error=/scratch/wz2999/experiments/poly4_diis_baselines/%j.err
# Classical DIIS settings (start cycle, subspace size) on the identical poly4 start, 6 arms, 300 frames, one L40S.
set -uo pipefail
END=${END:-300}
S=/scratch/wz2999/experiments; HERE=/home/wz2999/projects/QHFlow2-hres/experiments/31_scf_diis_baselines
OUT=${OUTPUT:-$S/poly4_diis_baselines}; WANDB_MODE=${WANDB_MODE:-online}
export PYTHONNOUSERSITE=1 TMPDIR=$S/hres_md10ps_h200/tmp
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 60 > "$OUT/gpu_util_${SLURM_JOB_ID}.csv" &
MONITOR=$!
singularity exec --nv --cleanenv \
  --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR",WANDB_MODE="$WANDB_MODE",SHARED_GPU_PROCESSES=1 \
  --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
  --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python "$HERE/run.py" --end "$END" --output "$OUT" ${ARMS:+--arms "$ARMS"} \
  --baseline $S/hres_md10ps_h200/baseline
rc=$?
kill $MONITOR 2>/dev/null
exit $rc

#!/bin/bash
#SBATCH --job-name=p4_l40s_test
#SBATCH --open-mode=append
#SBATCH --account=torch_pr_637_general
#SBATCH --partition=l40s_public
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/wz2999/experiments/long_10k_packed/l40s_test/%j.out
#SBATCH --error=/scratch/wz2999/experiments/long_10k_packed/l40s_test/%j.err
# L40S TEST: runs on checkpoint copies under long_10k_packed/l40s_test with W&B off; measures s/frame and GPU use.
# Three resumable replays share one GPU so that GPU utilization stays above the cluster threshold.
# Cycles and errors are unaffected; timings include contention and are labelled shared_gpu_processes=3.
# Clean timing comes from separate short solo jobs started from checkpoint_XXXXX.pt copies.
# Rerunning this script resumes every run from its latest.pt; finished runs exit after a short warm-up.
set -uo pipefail
END=${END:-10000}
S=/scratch/wz2999/experiments; E=/home/wz2999/projects/QHFlow2-hres/experiments
T=$S/long_10k_packed/l40s_test; LOG=$T; mkdir -p "$LOG"
export PYTHONNOUSERSITE=1 TMPDIR=$S/hres_md10ps_h200/tmp
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 > "$LOG/gpu_util_${SLURM_JOB_ID}.csv" &
MONITOR=$!
CPUS=($(python3 -c 'import os; print(*sorted(os.sched_getaffinity(0)))' 2>/dev/null))
launch() {  # name, cpu index offset, script, output, extra args...
  local name=$1 off=$2 script=$3 out=$4; shift 4
  local pin=()
  [ ${#CPUS[@]} -ge 9 ] && pin=(taskset -c "${CPUS[$off]},${CPUS[$((off+1))]},${CPUS[$((off+2))]}")
  "${pin[@]}" singularity exec --nv --cleanenv \
    --env LD_LIBRARY_PATH=/ext3/miniforge3/envs/srt/lib,OMP_NUM_THREADS=3,MKL_NUM_THREADS=3,OPENBLAS_NUM_THREADS=3,SLURM_CPUS_PER_TASK=3,SLURM_JOB_ID="$SLURM_JOB_ID",PYTHONNOUSERSITE=1,TMPDIR="$TMPDIR",WANDB_MODE=disabled,SHARED_GPU_PROCESSES=3 \
    --overlay /scratch/wz2999/srdft/overlay/envdir:ro \
    --bind /scratch,/home/wz2999/projects/QHFlow2-hres \
    /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
    /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python "$E/$script" --end "$END" --output "$T/$out" \
    --baseline $S/hres_md10ps_h200/baseline "$@" > "$LOG/${SLURM_JOB_ID}_${name}.out" 2> "$LOG/${SLURM_JOB_ID}_${name}.err" &
  PIDS+=($!); NAMES+=($name)
}
PIDS=(); NAMES=()
launch poly4_pair 0 22_poly4_d_loss/run.py poly4_d_loss --arms poly4,poly4_h_d_loss
launch batch4 3 23_poly4_d_loss_batch4/run.py poly4_d_loss_batch4 --arms batch4_recent
launch batch6 6 25_poly4_d_loss_batch6/run.py poly4_d_loss_batch6
echo "PIDS ${PIDS[*]} (${NAMES[*]}) cpus=${CPUS[*]}"
status=0
for i in 0 1 2; do wait ${PIDS[$i]}; rc=$?; echo "PROCESS ${NAMES[$i]} exit $rc"; [ $rc -ne 0 ] && status=$rc; done
kill $MONITOR 2>/dev/null
exit $status

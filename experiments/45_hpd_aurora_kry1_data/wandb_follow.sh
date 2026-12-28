#!/bin/bash
# Re-sync experiment 45 to W&B every 10 min while job $1 runs, then once more after it ends.
H=/home/wz2999/projects/QHFlow2-hres/experiments
py() { singularity exec --overlay /scratch/wz2999/srdft/overlay/envdir:ro /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif /scratch/wz2999/envs/extrapolation-gpu-validation/bin/python "$@"; }
while squeue -h -j "$1" | grep -q .; do py $H/wandb_sync.py --exps 45; sleep 600; done
py $H/wandb_sync.py --exps 45

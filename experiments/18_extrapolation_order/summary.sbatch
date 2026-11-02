#!/bin/bash
#SBATCH --job-name=poly_H_order
#SBATCH --requeue
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --partition=cs
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/wz2999/experiments/extrapolation_order/%A_%a.out
#SBATCH --error=/scratch/wz2999/experiments/extrapolation_order/%A_%a.err
set -euo pipefail
python3 /home/wz2999/projects/QHFlow2-hres/experiments/18_extrapolation_order/summarize.py

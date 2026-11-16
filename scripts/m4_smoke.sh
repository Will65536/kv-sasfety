#!/bin/bash
#SBATCH --account=bgxm-delta-gpu
#SBATCH --partition=gpuA100x4,gpuA40x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=kvsafety-m4
#SBATCH --output=results/m4_log.txt
# Delta (Slurm) wrapper; submit from the repo root: sbatch scripts/m4_smoke.sh
bash scripts/run_m4.sh

#!/bin/bash
#SBATCH --job-name=eedi_paired
#SBATCH --account=a0294
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node"; exit 1; }
cd /users/onitsure/EEDI
PYTHONUNBUFFERED=1 /users/onitsure/venvs/cqa/bin/python diag/paired_vs_irt.py

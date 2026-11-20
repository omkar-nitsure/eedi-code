#!/bin/bash
#SBATCH --job-name=eedi_epochs
#SBATCH --account=a0294
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Epoch-budget diagnostic (diag/epochs_diag.py): 3000 epochs, both settings, models, designs, lr in {1e-3, 1e-2, 3e-2, 1e-1}; K = 2, l2 1e-4.
set -uo pipefail
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node"; exit 1; }
cd /users/onitsure/EEDI
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=/users/onitsure/venvs/cqa/bin/python
echo "node $(hostname) start $(date)"
for S in S2 S1; do for M in jgcf lightgcn; do for G in signed unsigned; do for LR in 1e-3 1e-2 3e-2 1e-1; do echo "$S $M $G $LR"; done; done; done; done \
  | awk '{print NR-1 " " $0}' | xargs -P 16 -L 1 sh -c 'CUDA_VISIBLE_DEVICES=$(( $0 % 4 )) '"$PY"' diag/epochs_diag.py "$@" 2>&1 | tail -2' | sort
echo "end $(date)"

#!/bin/bash
# Regression reruns of jobs/text_check.sbatch step (2), run inside the check job's allocation after the first attempt failed
# (outputs_regress_text/S1 symlinks were missing). Same commands, GPUs and cores as the sbatch script.
set -uo pipefail
E=/users/onitsure/EEDI; PY=/users/onitsure/venvs/cqa/bin/python; L=$E/logs/tcheck_4046732
cd $E; export PYTHONUNBUFFERED=1
V="variant --setting S1 --device cuda --threads 8 --no-refit --out-root outputs_regress_text"
RP=""
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 $PY run_eedi.py $V --model lightgcn --design signed --qq none --temporal loss-month --layers 1 --lrs 0.01 --l2s 0.0001 > $L/regress_lightgcn_none.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 8-15 $PY run_eedi.py $V --model lightgcn --design signed --qq jaccard --temporal edge-month --layers 1 --lrs 0.01 --l2s 0.0001 > $L/regress_lightgcn_jaccard.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 $PY run_eedi.py $V --model jgcf --design signed --qq leaf --temporal edge-week --layers 1 --lrs 0.001 --l2s 1e-05 > $L/regress_jgcf.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 80-87 $PY run_eedi.py $V --model hiter --design signed --qq leaf --temporal none --layers 1 --lrs 0.001 --l2s 1e-05 > $L/regress_hiter.log 2>&1 &
RP="$RP $!"
wait $RP
echo "regression reruns done $(date +%T)"

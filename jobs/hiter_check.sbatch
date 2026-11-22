#!/bin/bash
#SBATCH --job-name=eedi_hcheck
#SBATCH --account=a0294
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Checks before the HiTER run: (1) the full test suite (old tests = regression of the shared code; tests/test_hiter.py), CPU;
# (2) GPU regression: one LightGCN and one JGCF grid point rerun with the new code must equal the saved records bit for bit;
# (3) HiTER on GPU: 300-epoch timing alone on a GPU and 4 per GPU (the production packing), memory, stability at lr 1e-2.
set -uo pipefail
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node"; exit 1; }
E=/users/onitsure/EEDI; PY=/users/onitsure/venvs/cqa/bin/python; L=$E/logs/hcheck_$SLURM_JOB_ID
mkdir -p $L; cd $E; export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 15 > $L/nvsmi.log 2>&1 &
MON=$!
# (1) tests on CPU cores of socket 3 (GPU 3 unused by the tests)
i=0; TP=""
for t in metrics models data baselines train hiter; do
  c0=$((216 + 12 * i)); ( EEDI_THREADS=12 taskset -c $c0-$((c0 + 11)) $PY tests/test_$t.py > $L/test_$t.log 2>&1; echo "test_$t exit $?" >> $L/tests_exit.log ) &
  TP="$TP $!"; i=$((i + 1))
done
# (2) GPU regression, GPU 0 and 1
V="variant --setting S1 --device cuda --threads 8 --no-refit --out-root outputs_regress_hiter"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 $PY run_eedi.py $V --model lightgcn --design signed --qq none --temporal loss-month --layers 1 --lrs 0.01 --l2s 0.0001 > $L/regress_lightgcn.log 2>&1 &
R1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 $PY run_eedi.py $V --model jgcf --design signed --qq leaf --temporal edge-week --layers 1 --lrs 0.001 --l2s 1e-05 > $L/regress_jgcf.log 2>&1 &
R2=$!
# (3) HiTER timing: alone on GPU 2 (K3, the slowest), then 4 at once on GPU 2
H="variant --setting S1 --model hiter --design signed --device cuda --threads 8 --no-refit --epochs 300 --out-root outputs_smoke_hiter"
CUDA_VISIBLE_DEVICES=2 taskset -c 144-151 $PY run_eedi.py $H --qq leaf --temporal edge-month --layers 3 --lrs 0.001 --l2s 0.0001 > $L/hiter_alone.log 2>&1
echo "hiter alone exit $?"
HP=""
for k in 0 1 2 3; do
  tmp=$([ $k -lt 2 ] && echo loss-month || echo none); lr=$([ $((k % 2)) -eq 0 ] && echo 0.01 || echo 0.001)
  CUDA_VISIBLE_DEVICES=2 taskset -c $((152 + 8 * k))-$((159 + 8 * k)) $PY run_eedi.py $H --qq none --temporal $tmp --layers 3 --lrs $lr --l2s 1e-05 > $L/hiter_packed_$k.log 2>&1 &
  HP="$HP $!"
done
wait $HP; echo "hiter packed done"
wait $R1 $R2; echo "regression runs done"
$PY - <<'PY' > $L/regress_compare.log 2>&1
import json, numpy as np
ok = True
for rel in ("S1/lightgcn/signed/qq-none__t-loss-month/trainonly/K1_lr0.01_l20.0001", "S1/jgcf/signed/qq-leaf__t-edge-week/trainonly/K1_lr0.001_l21e-05"):
    a, b = json.load(open(f"outputs/{rel}.json")), json.load(open(f"outputs_regress_hiter/{rel}.json"))
    same = all(a[k] == b[k] for k in ("best_epoch", "val", "test", "curve", "epochs_run", "diverged_at_epoch"))
    la, lb = np.load(f"outputs/{rel}.npz")["test_logits"], np.load(f"outputs_regress_hiter/{rel}.npz")["test_logits"]
    same = same and np.array_equal(la, lb)
    ok &= same
    print(rel, "BIT-IDENTICAL" if same else "DIFFERENT", a["best_epoch"], b["best_epoch"], a["test"]["acc_student"], b["test"]["acc_student"])
print("REGRESSION_OK" if ok else "REGRESSION_FAIL")
PY
cat $L/regress_compare.log
wait $TP; cat $L/tests_exit.log
for f in $L/hiter_*.log; do echo "== $f"; tail -2 $f; done
kill $MON
echo "== end $(date)"

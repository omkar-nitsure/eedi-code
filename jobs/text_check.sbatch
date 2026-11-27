#!/bin/bash
#SBATCH --job-name=eedi_tcheck
#SBATCH --account=a0294
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --time=00:45:00
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Checks before the question-text run (lightgcn with the text question graphs; lightgcn-tproj / lightgcn-tpca):
# (1) the full test suite on CPU (old tests = regression of the shared code; tests/test_text.py = the new code);
# (2) GPU regression: four existing grid points (LightGCN qq-none and qq-jaccard, JGCF qq-leaf, HiTER qq-leaf) rerun with the new code
#     must equal the saved records bit for bit;
# (3) the new models on GPU, full 3000-epoch grid points: one variant with refit run twice on two GPUs (must be bit-identical), timing
#     alone on a GPU and 4 per GPU (the production packing), check_records on the smoke folder.
set -uo pipefail
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node"; exit 1; }
E=/users/onitsure/EEDI; PY=/users/onitsure/venvs/cqa/bin/python; L=$E/logs/tcheck_$SLURM_JOB_ID
mkdir -p $L; cd $E; export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 15 > $L/nvsmi.log 2>&1 &
MON=$!
for R in outputs_smoke_text outputs_smoke_text2 outputs_regress_text; do
  mkdir -p $R/S1
  for f in pairs_test.npz pairs_val.npz data.json baselines.json; do ln -sfn ../../outputs/S1/$f $R/S1/$f; done
done
# (1) tests on the CPU cores of socket 3 (GPU 3 unused)
i=0; TP=""
for t in metrics models data baselines train hiter; do
  c0=$((216 + 8 * i)); ( EEDI_THREADS=8 OMP_NUM_THREADS=8 taskset -c $c0-$((c0 + 7)) $PY tests/test_$t.py > $L/test_$t.log 2>&1; echo "test_$t exit $?" >> $L/tests_exit.log ) &
  TP="$TP $!"; i=$((i + 1))
done
( EEDI_THREADS=24 OMP_NUM_THREADS=24 taskset -c 264-287 $PY tests/test_text.py > $L/test_text.log 2>&1; echo "test_text exit $?" >> $L/tests_exit.log ) &
TP="$TP $!"
# (2) GPU regression: GPU 0 (LightGCN x2), GPU 1 (JGCF, HiTER)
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
# (3a) determinism: the same tproj variant (K3 lr 1e-3 l2 1e-4, grid point + refit) on GPU 2 alone (= the timing alone) and on GPU 3
S="variant --setting S1 --design signed --device cuda --threads 8 --layers 3 --lrs 0.001 --l2s 0.0001"
CUDA_VISIBLE_DEVICES=3 taskset -c 208-215 $PY run_eedi.py $S --model lightgcn-tproj --qq text --temporal loss-month --out-root outputs_smoke_text2 > $L/smoke_twin.log 2>&1 &
TW=$!
CUDA_VISIBLE_DEVICES=2 taskset -c 144-151 $PY run_eedi.py $S --model lightgcn-tproj --qq text --temporal loss-month --out-root outputs_smoke_text > $L/smoke_alone.log 2>&1
echo "smoke alone exit $? $(date +%T)"
# (3b) 4 at once on GPU 2: both text models, all three graphs, all temporal modes, both learning rates
P="variant --setting S1 --design signed --device cuda --threads 8 --no-refit --layers 3 --l2s 1e-05 --out-root outputs_smoke_text"
PP=""
CUDA_VISIBLE_DEVICES=2 taskset -c 152-159 $PY run_eedi.py $P --model lightgcn-tpca --qq text-jaccard --temporal edge-month --lrs 0.01 > $L/smoke_packed_0.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=2 taskset -c 160-167 $PY run_eedi.py $P --model lightgcn --qq text --temporal none --lrs 0.001 > $L/smoke_packed_1.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=2 taskset -c 168-175 $PY run_eedi.py $P --model lightgcn-tproj --qq none --temporal edge-month --lrs 0.01 > $L/smoke_packed_2.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=2 taskset -c 176-183 $PY run_eedi.py $P --model lightgcn-tpca --qq none --temporal loss-month --lrs 0.001 > $L/smoke_packed_3.log 2>&1 &
PP="$PP $!"
wait $PP; echo "smoke packed done $(date +%T)"
wait $TW; echo "smoke twin exit $?"
wait $RP; echo "regression runs done $(date +%T)"
$PY - <<'PY' > $L/compare.log 2>&1
import json, glob, numpy as np
ok = True
KEYS = ("best_epoch", "val", "test", "curve", "epochs_run", "diverged_at_epoch")
for old, rel in (("outputs", "S1/lightgcn/signed/qq-none__t-loss-month/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs", "S1/lightgcn/signed/qq-jaccard__t-edge-month/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs", "S1/jgcf/signed/qq-leaf__t-edge-week/trainonly/K1_lr0.001_l21e-05"),
                 ("outputs_hiter", "S1/hiter/signed/qq-leaf__t-none/trainonly/K1_lr0.001_l21e-05")):
    a, b = json.load(open(f"{old}/{rel}.json")), json.load(open(f"outputs_regress_text/{rel}.json"))
    same = all(a[k] == b[k] for k in KEYS) and a.get("curvature_c") == b.get("curvature_c") and a["qq_info"] == b["qq_info"]
    same = same and np.array_equal(np.load(f"{old}/{rel}.npz")["test_logits"], np.load(f"outputs_regress_text/{rel}.npz")["test_logits"])
    ok &= same
    print(rel, "BIT-IDENTICAL" if same else "DIFFERENT", a["best_epoch"], b["best_epoch"], a["test"]["acc_student"], b["test"]["acc_student"])
print("REGRESSION_OK" if ok else "REGRESSION_FAIL")
v = "S1/lightgcn-tproj/signed/qq-text__t-loss-month"
twin = True
for f in ("trainonly/K3_lr0.001_l20.0001", "refit"):
    a, b = json.load(open(f"outputs_smoke_text/{v}/{f}.json")), json.load(open(f"outputs_smoke_text2/{v}/{f}.json"))
    same = all(a[k] == b[k] for k in KEYS) and np.array_equal(np.load(f"outputs_smoke_text/{v}/{f}.npz")["test_logits"],
                                                              np.load(f"outputs_smoke_text2/{v}/{f}.npz")["test_logits"])
    twin &= same
    print(v, f, "GPU2 == GPU3" if same else "GPU2 != GPU3", a["best_epoch"], a["val"] and a["val"]["acc_student"], a["test"]["acc_student"])
print("GPU_TWIN_OK" if twin else "GPU_TWIN_FAIL")
for p in sorted(glob.glob("outputs_smoke_text/S1/*/signed/*/trainonly/*.json")):
    r = json.load(open(p))
    print(f"{p[len('outputs_smoke_text/S1/'):]}: best_epoch {r['best_epoch']} val {r['val']['acc_student']:.4f} test {r['test']['acc_student']:.4f} "
          f"diverged {r['diverged_at_epoch']} {r['elapsed_s']:.0f}s")
PY
cat $L/compare.log
$PY -I check_records.py outputs_smoke_text > $L/check_records_smoke.log 2>&1; tail -3 $L/check_records_smoke.log
wait $TP; cat $L/tests_exit.log
for f in $L/smoke_*.log; do echo "== $f"; tail -2 $f; done
kill $MON
echo "== end $(date)"

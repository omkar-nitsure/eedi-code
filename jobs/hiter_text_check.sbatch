#!/bin/bash
#SBATCH --job-name=eedi_htcheck
#SBATCH --account=a0294
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --time=00:45:00
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Checks before the HiTER question-text run (hiter with the text question graphs; hiter-tproj / hiter-tpca):
# (1) the full test suite on CPU (socket 3): the old tests = regression of the shared code, tests/test_hiter_text.py = the new code;
# (2) GPU regression (GPU 0): five existing grid points rerun with the new code must equal the saved records bit for bit: HiTER qq-leaf
#     (lr 1e-3, full 3000 epochs), HiTER qq-jaccard edge-month (lr 1e-2, diverges: the divergence path), LightGCN qq-none, lightgcn-tpca
#     qq-text (the PCA path), lightgcn-tproj qq-text-jaccard;
# (3) the new models on GPU: hiter-tproj and hiter-tpca, grid point (3000 epochs) + refit, each run on GPU 2 and on GPU 3 (must be
#     bit-identical); production packing on GPU 1: 3 K3 points at once (300 epochs, memory and speed), then 3 more incl. lr 1e-2
#     (own folders); check_records on the smoke folders.
set -uo pipefail
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node"; exit 1; }
E=/users/onitsure/EEDI; PY=/users/onitsure/venvs/cqa/bin/python; L=$E/logs/htcheck_$SLURM_JOB_ID
mkdir -p $L; cd $E; export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 10 > $L/nvsmi.log 2>&1 &
MON=$!
for R in outputs_smoke_hiter_text outputs_smoke_hiter_text2 outputs_smoke_hiter_text_pack outputs_smoke_hiter_text_lr2 outputs_regress_hiter_text; do
  # run_eedi skips existing records: leftovers of an earlier check would make the comparisons below meaningless
  if [ -d $R/S1 ] && [ -n "$(find $R/S1 -mindepth 2 -name '*.json' | head -1)" ]; then echo "STALE RECORDS in $R: remove them first"; kill $MON; exit 1; fi
  mkdir -p $R/S1
  for f in pairs_test.npz pairs_val.npz data.json baselines.json; do ln -sfn ../../outputs/S1/$f $R/S1/$f; done
done
# (1) tests on the CPU cores of socket 3 (no GPU process uses them)
i=0; TP=""
for t in metrics models data baselines train; do
  c0=$((216 + 8 * i)); ( EEDI_THREADS=8 OMP_NUM_THREADS=8 taskset -c $c0-$((c0 + 7)) $PY tests/test_$t.py > $L/test_$t.log 2>&1; echo "test_$t exit $?" >> $L/tests_exit.log ) &
  TP="$TP $!"; i=$((i + 1))
done
( EEDI_THREADS=8 OMP_NUM_THREADS=8 taskset -c 256-263 $PY tests/test_hiter.py > $L/test_hiter.log 2>&1; echo "test_hiter exit $?" >> $L/tests_exit.log ) &
TP="$TP $!"
( EEDI_THREADS=8 OMP_NUM_THREADS=8 taskset -c 264-271 $PY tests/test_text.py > $L/test_text.log 2>&1; echo "test_text exit $?" >> $L/tests_exit.log ) &
TP="$TP $!"
( EEDI_THREADS=16 OMP_NUM_THREADS=16 taskset -c 272-287 $PY tests/test_hiter_text.py > $L/test_hiter_text.log 2>&1; echo "test_hiter_text exit $?" >> $L/tests_exit.log ) &
TP="$TP $!"
# (2) GPU regression on GPU 0
V="variant --setting S1 --device cuda --threads 8 --no-refit --out-root outputs_regress_hiter_text --design signed --layers 1"
RP=""
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 $PY run_eedi.py $V --model hiter --qq leaf --temporal none --lrs 0.001 --l2s 1e-05 > $L/regress_hiter_leaf.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 8-15 $PY run_eedi.py $V --model hiter --qq jaccard --temporal edge-month --lrs 0.01 --l2s 0.0001 > $L/regress_hiter_jaccard_div.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 16-23 $PY run_eedi.py $V --model lightgcn --qq none --temporal loss-month --lrs 0.01 --l2s 0.0001 > $L/regress_lightgcn.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 24-31 $PY run_eedi.py $V --model lightgcn-tpca --qq text --temporal none --lrs 0.01 --l2s 0.0001 > $L/regress_lightgcn_tpca.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 32-39 $PY run_eedi.py $V --model lightgcn-tproj --qq text-jaccard --temporal loss-month --lrs 0.001 --l2s 1e-05 > $L/regress_lightgcn_tproj.log 2>&1 &
RP="$RP $!"
# (3a) determinism: hiter-tproj and hiter-tpca (K1 lr 1e-3, grid point + refit) on GPU 2 and, identically, on GPU 3
S="variant --setting S1 --design signed --device cuda --threads 8 --layers 1 --lrs 0.001"
TW=""
CUDA_VISIBLE_DEVICES=2 taskset -c 144-151 $PY run_eedi.py $S --model hiter-tproj --qq text --temporal loss-month --l2s 0.0001 --out-root outputs_smoke_hiter_text > $L/twin_tproj_a.log 2>&1 &
TW="$TW $!"
CUDA_VISIBLE_DEVICES=2 taskset -c 152-159 $PY run_eedi.py $S --model hiter-tpca --qq text-jaccard --temporal edge-month --l2s 1e-05 --out-root outputs_smoke_hiter_text > $L/twin_tpca_a.log 2>&1 &
TW="$TW $!"
CUDA_VISIBLE_DEVICES=3 taskset -c 160-167 $PY run_eedi.py $S --model hiter-tproj --qq text --temporal loss-month --l2s 0.0001 --out-root outputs_smoke_hiter_text2 > $L/twin_tproj_b.log 2>&1 &
TW="$TW $!"
CUDA_VISIBLE_DEVICES=3 taskset -c 168-175 $PY run_eedi.py $S --model hiter-tpca --qq text-jaccard --temporal edge-month --l2s 1e-05 --out-root outputs_smoke_hiter_text2 > $L/twin_tpca_b.log 2>&1 &
TW="$TW $!"
# (3b) production packing on GPU 1 (3 per GPU, production cores 72 + 16 w): three K3 points at once, 300 epochs, then three more
P="variant --setting S1 --design signed --device cuda --threads 8 --no-refit --epochs 300 --layers 3"
echo "packed A start $(date +%T)"
PP=""
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 $PY run_eedi.py $P --model hiter-tproj --qq text --temporal loss-month --lrs 0.001 --l2s 0.0001 --out-root outputs_smoke_hiter_text_pack > $L/packed_a0.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 88-95 $PY run_eedi.py $P --model hiter-tpca --qq text-jaccard --temporal edge-month --lrs 0.001 --l2s 1e-05 --out-root outputs_smoke_hiter_text_pack > $L/packed_a1.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 104-111 $PY run_eedi.py $P --model hiter --qq text --temporal none --lrs 0.001 --l2s 0.0001 --out-root outputs_smoke_hiter_text_pack > $L/packed_a2.log 2>&1 &
PP="$PP $!"
wait $PP; echo "packed A done $(date +%T)"
PP=""
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 $PY run_eedi.py $P --model hiter --qq text-jaccard --temporal loss-month --lrs 0.001 --l2s 1e-05 --out-root outputs_smoke_hiter_text_pack > $L/packed_b0.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 88-95 $PY run_eedi.py $P --model hiter-tproj --qq none --temporal edge-month --lrs 0.01 --l2s 0.0001 --out-root outputs_smoke_hiter_text_lr2 > $L/packed_b1.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 104-111 $PY run_eedi.py $P --model hiter-tpca --qq none --temporal none --lrs 0.01 --l2s 1e-05 --out-root outputs_smoke_hiter_text_lr2 > $L/packed_b2.log 2>&1 &
PP="$PP $!"
wait $PP; echo "packed B done $(date +%T)"
wait $TW; echo "twins done $(date +%T)"
wait $RP; echo "regression runs done $(date +%T)"
$PY - <<'PY' > $L/compare.log 2>&1
import glob, json
import numpy as np
KEYS = ("best_epoch", "val", "test", "curve", "epochs_run", "diverged_at_epoch")
ok = True
for old, rel in (("outputs_hiter", "S1/hiter/signed/qq-leaf__t-none/trainonly/K1_lr0.001_l21e-05"),
                 ("outputs_hiter", "S1/hiter/signed/qq-jaccard__t-edge-month/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs", "S1/lightgcn/signed/qq-none__t-loss-month/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs_text", "S1/lightgcn-tpca/signed/qq-text__t-none/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs_text", "S1/lightgcn-tproj/signed/qq-text-jaccard__t-loss-month/trainonly/K1_lr0.001_l21e-05")):
    a, b = json.load(open(f"{old}/{rel}.json")), json.load(open(f"outputs_regress_hiter_text/{rel}.json"))
    same = all(a[k] == b[k] for k in KEYS) and a.get("curvature_c") == b.get("curvature_c") and a["qq_info"] == b["qq_info"]
    same = same and a.get("text_features") == b.get("text_features")
    same = same and np.array_equal(np.load(f"{old}/{rel}.npz")["test_logits"], np.load(f"outputs_regress_hiter_text/{rel}.npz")["test_logits"])
    ok &= same
    print(rel, "BIT-IDENTICAL" if same else "DIFFERENT", a["best_epoch"], b["best_epoch"], a["diverged_at_epoch"], b["diverged_at_epoch"],
          a["test"]["acc_student"], b["test"]["acc_student"])
print("REGRESSION_OK" if ok else "REGRESSION_FAIL")
twin = True
for v, pt in (("S1/hiter-tproj/signed/qq-text__t-loss-month", "K1_lr0.001_l20.0001"), ("S1/hiter-tpca/signed/qq-text-jaccard__t-edge-month", "K1_lr0.001_l21e-05")):
    for f in (f"trainonly/{pt}", "refit"):
        a, b = json.load(open(f"outputs_smoke_hiter_text/{v}/{f}.json")), json.load(open(f"outputs_smoke_hiter_text2/{v}/{f}.json"))
        same = all(a[k] == b[k] for k in KEYS) and a["curvature_c"] == b["curvature_c"] and np.array_equal(
            np.load(f"outputs_smoke_hiter_text/{v}/{f}.npz")["test_logits"], np.load(f"outputs_smoke_hiter_text2/{v}/{f}.npz")["test_logits"])
        twin &= same
        print(v, f, "GPU2 == GPU3" if same else "GPU2 != GPU3", a["best_epoch"], a["val"] and a["val"]["acc_student"], a["test"]["acc_student"],
              f"c {a['curvature_c']:.4f}", f"{a['elapsed_s']:.0f}s")
print("GPU_TWIN_OK" if twin else "GPU_TWIN_FAIL")
for root in ("outputs_smoke_hiter_text", "outputs_smoke_hiter_text_pack", "outputs_smoke_hiter_text_lr2"):
    for p in sorted(glob.glob(f"{root}/S1/*/signed/*/trainonly/*.json")):
        r = json.load(open(p))
        print(f"{p}: epochs {r['epochs']} best_epoch {r['best_epoch']} val {r['val']['acc_student']:.4f} test {r['test']['acc_student']:.4f} "
              f"diverged {r['diverged_at_epoch']} c {r['curvature_c']:.4f} {r['elapsed_s']:.0f}s")
PY
cat $L/compare.log
# twins (grid point + refit): CHECK_OK expected; packed (--no-refit): the only problems allowed are the missing refits
$PY -I check_records.py outputs_smoke_hiter_text > $L/check_records_smoke.log 2>&1; tail -3 $L/check_records_smoke.log
$PY -I check_records.py outputs_smoke_hiter_text2 > $L/check_records_smoke2.log 2>&1; tail -3 $L/check_records_smoke2.log
$PY -I check_records.py outputs_smoke_hiter_text_pack > $L/check_records_pack.log 2>&1
NOTHER=$(sed -n '/^PROBLEMS:/,$p' $L/check_records_pack.log | tail -n +2 | grep -vc ': missing refit.json$')
echo "packed check_records: $(head -1 $L/check_records_pack.log); problems other than missing refits: $NOTHER"
[ "$NOTHER" -eq 0 ] && echo "PACK_CHECK_OK" || echo "PACK_CHECK_FAIL"
wait $TP; cat $L/tests_exit.log
for f in $L/twin_*.log $L/packed_*.log $L/regress_*.log; do echo "== $f"; tail -2 $f; done
echo "max memory per GPU (MiB):"; awk -F', ' '{gsub(/ MiB/, "", $3); if ($3 > m[$2]) m[$2] = $3} END {for (k in m) print "  gpu", k, m[k]}' $L/nvsmi.log
kill $MON
echo "== end $(date)"

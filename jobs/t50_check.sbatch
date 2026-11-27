#!/bin/bash
#SBATCH --job-name=eedi_t50check
#SBATCH --account=a0294
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Checks before the threshold-50 run (all 66 variants of report/eedi_results_tables.tex with students of > 50 answers, outputs_t50/):
# (1) the full test suite on CPU: the 8 old suites (regression of the shared code at the default threshold 200) and tests/test_t50.py
#     (the threshold option: data, split, graphs, PCA scale, run_eedi end to end at threshold 50, guards); diag/threshold_results.py
#     --merged-200 (the results script on the threshold-200 records = the three earlier results scripts) and diag/make_latex_tables.py
#     (default mode and --root mode on those records = report/eedi_results_tables.tex, byte for byte);
# (2) GPU regression (GPU 0, GPU 2/3): seven existing threshold-200 grid points rerun with the new code must equal the saved records bit
#     for bit: hiter qq-leaf (lr 1e-3), hiter qq-jaccard edge-month and hiter-tproj qq-none edge-month (lr 1e-2, diverge), lightgcn
#     qq-none, lightgcn-tpca qq-text, lightgcn-tproj qq-text-jaccard, hiter-tpca qq-text loss-month (lr 1e-3);
# (3) threshold 50 on GPU: hiter-tpca and lightgcn-tproj, grid point (3000 epochs) + refit, each on GPU 2 and on GPU 3 (must be
#     bit-identical); production packing on GPU 1: three HiTER K3 runs at once (300 epochs + refit; the peak GPU memory decides 3 or 2
#     workers per GPU in jobs/t50_finish.sbatch), then three lr 1e-2 runs (the divergence path at threshold 50); check_records on the
#     smoke folders;
# (4) the pipeline, after the GPU tests: jobs/t50_finish.sbatch itself (T50_SMOKE=1) on 2 variants x 12 points of 20 epochs + 2 refits
#     in outputs_smoke_t50_pipe: run_all.sbatch with MIN_ANSWERS=50 (prepare, baselines of S1 and S2), the refit step's linked
#     prepare / baselines claims, check_records CHECK_OK; its prepared files must equal those of outputs_smoke_t50.
# tests/test_t50.py runs as four processes (groups): data + graphs + reused data tests + reused baseline tests; reused training tests;
# reused model training tests; end to end + guards.
set -uo pipefail
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node"; exit 1; }
E=/users/onitsure/EEDI; PY=/users/onitsure/venvs/cqa/bin/python; L=$E/logs/t50check_$SLURM_JOB_ID
mkdir -p $L; cd $E; export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 2 > $L/nvsmi.log 2>&1 &
MON=$!
S50=outputs_smoke_t50
for R in $S50 outputs_smoke_t50b outputs_smoke_t50_pack outputs_smoke_t50_lr2 outputs_regress_t50 outputs_smoke_t50_pipe logs/claims_smoke_t50_points logs/claims_smoke_t50_refit; do
  # run_eedi skips existing records: leftovers of an earlier check would make the comparisons below meaningless
  if [ -e $R ]; then echo "STALE FOLDER $R: remove it first"; kill $MON; exit 1; fi
done
mkdir -p outputs_regress_t50/S1
for f in pairs_test.npz pairs_val.npz data.json baselines.json; do ln -s ../../outputs/S1/$f outputs_regress_t50/S1/$f; done
# threshold-50 smoke root: prepare and baselines (both settings); the other smoke roots link to its S1 files
taskset -c 200-215 $PY run_eedi.py prepare --min-answers 50 --out-root $S50 > $L/prepare_smoke.log 2>&1 || { echo "PREPARE FAILED"; cat $L/prepare_smoke.log; kill $MON; exit 1; }
for R in outputs_smoke_t50b outputs_smoke_t50_pack outputs_smoke_t50_lr2; do
  mkdir -p $R/S1
  for f in pairs_test.npz pairs_val.npz data.json baselines.json; do ln -s ../../$S50/S1/$f $R/S1/$f; done
done
# baselines of both prepared settings (check_records wants a baselines.json for every setting with pair files)
( taskset -c 200-215 $PY run_eedi.py baselines --setting S1 --min-answers 50 --out-root $S50 > $L/baselines_smoke.log 2>&1 \
    && taskset -c 200-215 $PY run_eedi.py baselines --setting S2 --min-answers 50 --out-root $S50 >> $L/baselines_smoke.log 2>&1
  echo "baselines exit $?" >> $L/baselines_smoke.log ) &
BP=$!
# (1) tests: the old suites on socket 3, test_t50 and the results / LaTeX checks on socket 2 (cores 176-199; GPU 2/3 runs use 144-175)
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
for g in "184-199 16 data graphs reuse_data reuse_baselines" "48-63 16 reuse_train" "120-135 16 reuse_models" "136-143 8 e2e"; do
  set -- $g; cores=$1; nt=$2; shift 2; name=$(echo "$@" | tr ' ' '_')
  ( EEDI_THREADS=$nt OMP_NUM_THREADS=$nt taskset -c $cores $PY tests/test_t50.py "$@" > $L/test_t50_$name.log 2>&1; echo "test_t50_$name exit $?" >> $L/tests_exit.log ) &
  TP="$TP $!"
done
V200=$L/view200
( OMP_NUM_THREADS=8 taskset -c 176-183 $PY diag/threshold_results.py --merged-200 $V200 --out $L/t200_results.json > $L/threshold_results_200.log 2>&1
  echo "threshold_results exit $?" >> $L/threshold_results_200.log
  OMP_NUM_THREADS=8 taskset -c 176-183 $PY diag/make_latex_tables.py --out $L/default.tex > $L/latex.log 2>&1 \
    && cmp $L/default.tex report/eedi_results_tables.tex >> $L/latex.log 2>&1 && echo LATEX_DEFAULT_OK >> $L/latex.log
  OMP_NUM_THREADS=8 taskset -c 176-183 $PY diag/make_latex_tables.py --root $V200 --results $L/t200_results.json --out $L/one_root_200.tex >> $L/latex.log 2>&1 \
    && cmp $L/one_root_200.tex report/eedi_results_tables.tex >> $L/latex.log 2>&1 && echo LATEX_ONE_ROOT_OK >> $L/latex.log ) &
TP="$TP $!"
# (2) GPU regression at the default threshold (GPU 0; the full-length hiter-tpca point on GPU 2)
V="variant --setting S1 --device cuda --threads 8 --no-refit --out-root outputs_regress_t50 --design signed --layers 1"
RP=""
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 $PY run_eedi.py $V --model hiter --qq leaf --temporal none --lrs 0.001 --l2s 1e-05 > $L/regress_hiter_leaf.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 8-15 $PY run_eedi.py $V --model hiter --qq jaccard --temporal edge-month --lrs 0.01 --l2s 0.0001 > $L/regress_hiter_jaccard_div.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 16-23 $PY run_eedi.py $V --model hiter-tproj --qq none --temporal edge-month --lrs 0.01 --l2s 0.0001 > $L/regress_hiter_tproj_div.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 24-31 $PY run_eedi.py $V --model lightgcn --qq none --temporal loss-month --lrs 0.01 --l2s 0.0001 > $L/regress_lightgcn.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 32-39 $PY run_eedi.py $V --model lightgcn-tpca --qq text --temporal none --lrs 0.01 --l2s 0.0001 > $L/regress_lightgcn_tpca.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 40-47 $PY run_eedi.py $V --model lightgcn-tproj --qq text-jaccard --temporal loss-month --lrs 0.001 --l2s 1e-05 > $L/regress_lightgcn_tproj.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=2 taskset -c 168-175 $PY run_eedi.py $V --model hiter-tpca --qq text --temporal loss-month --lrs 0.001 --l2s 0.0001 > $L/regress_hiter_tpca.log 2>&1 &
RP="$RP $!"
# (3a) threshold 50, determinism: hiter-tpca and lightgcn-tproj (K1 lr 1e-3, grid point + refit) on GPU 2 and, identically, on GPU 3
S="variant --setting S1 --min-answers 50 --design signed --device cuda --threads 8 --layers 1 --lrs 0.001"
TW=""
CUDA_VISIBLE_DEVICES=2 taskset -c 144-151 $PY run_eedi.py $S --model hiter-tpca --qq text --temporal loss-month --l2s 0.0001 --out-root $S50 > $L/twin_hiter_tpca_a.log 2>&1 &
TW="$TW $!"
CUDA_VISIBLE_DEVICES=2 taskset -c 152-159 $PY run_eedi.py $S --model lightgcn-tproj --qq text-jaccard --temporal edge-month --l2s 1e-05 --out-root $S50 > $L/twin_lightgcn_tproj_a.log 2>&1 &
TW="$TW $!"
CUDA_VISIBLE_DEVICES=3 taskset -c 112-119 $PY run_eedi.py $S --model hiter-tpca --qq text --temporal loss-month --l2s 0.0001 --out-root outputs_smoke_t50b > $L/twin_hiter_tpca_b.log 2>&1 &
TW="$TW $!"
CUDA_VISIBLE_DEVICES=3 taskset -c 160-167 $PY run_eedi.py $S --model lightgcn-tproj --qq text-jaccard --temporal edge-month --l2s 1e-05 --out-root outputs_smoke_t50b > $L/twin_lightgcn_tproj_b.log 2>&1 &
TW="$TW $!"
# (3b) production packing on GPU 1 (production cores 72 + 16 w): three HiTER K3 runs at once, 300 epochs + refit, then three lr 1e-2 runs
P="variant --setting S1 --min-answers 50 --design signed --device cuda --threads 8 --epochs 300 --layers 3"
echo "packed A start $(date +%T)"
PP=""
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 $PY run_eedi.py $P --model hiter-tproj --qq text --temporal loss-month --lrs 0.001 --l2s 0.0001 --out-root outputs_smoke_t50_pack > $L/packed_a0.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 88-95 $PY run_eedi.py $P --model hiter-tpca --qq text-jaccard --temporal edge-month --lrs 0.001 --l2s 1e-05 --out-root outputs_smoke_t50_pack > $L/packed_a1.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 104-111 $PY run_eedi.py $P --model hiter --qq leaf --temporal none --lrs 0.001 --l2s 0.0001 --out-root outputs_smoke_t50_pack > $L/packed_a2.log 2>&1 &
PP="$PP $!"
wait $PP; echo "packed A done $(date +%T)"
PP=""
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 $PY run_eedi.py $P --no-refit --model hiter --qq text-jaccard --temporal loss-month --lrs 0.01 --l2s 1e-05 --out-root outputs_smoke_t50_lr2 > $L/packed_b0.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 88-95 $PY run_eedi.py $P --no-refit --model hiter-tproj --qq none --temporal edge-month --lrs 0.01 --l2s 0.0001 --out-root outputs_smoke_t50_lr2 > $L/packed_b1.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 104-111 $PY run_eedi.py $P --no-refit --model lightgcn-tpca --qq text --temporal none --lrs 0.01 --l2s 1e-05 --out-root outputs_smoke_t50_lr2 > $L/packed_b2.log 2>&1 &
PP="$PP $!"
wait $PP; echo "packed B done $(date +%T)"
wait $TW; echo "twins done $(date +%T)"
wait $RP; echo "regression runs done $(date +%T)"
wait $BP; tail -1 $L/baselines_smoke.log
# (4) the pipeline (GPUs free now)
echo "pipeline start $(date +%T)"
T50_SMOKE=1 T50_OUT=outputs_smoke_t50_pipe T50_TASKS_POINTS=$E/jobs/tasks_t50_smoke_points.txt T50_TASKS_REFIT=$E/jobs/tasks_t50_smoke_refit.txt \
  T50_CLAIM_POINTS=$E/logs/claims_smoke_t50_points T50_CLAIM_REFIT=$E/logs/claims_smoke_t50_refit T50_EPOCHS=20 PER_GPU=1 \
  bash jobs/t50_finish.sbatch > $L/pipeline.log 2>&1
echo "pipeline exit $? $(date +%T)" | tee -a $L/pipeline.log
$PY - <<'PY' > $L/pipeline_check.log 2>&1
import json, os
import numpy as np
E = "/users/onitsure/EEDI"
CP, CR, R = f"{E}/logs/claims_smoke_t50_points", f"{E}/logs/claims_smoke_t50_refit", f"{E}/outputs_smoke_t50_pipe"
ok = True
for c in ("_prepare", "_baselines_S1", "_baselines_S2"):
    link = os.path.islink(f"{CR}/{c}") and os.path.realpath(f"{CR}/{c}") == os.path.realpath(f"{CP}/{c}")
    once = os.path.exists(f"{CP}/{c}/done") and len(open(f"{CP}/{c}/owner").read().splitlines()) == 1
    ok &= link and once
    print(c, "refit claim = link to the points claim" if link else "NOT A LINK", "| done, one owner" if once else "| NOT DONE ONCE")
ok &= not os.path.exists(f"{CP}/_taken_over") and not os.path.exists(f"{CR}/_taken_over")
for st in ("S1", "S2"):
    a, b = json.load(open(f"{R}/{st}/data.json")), json.load(open(f"{E}/outputs_smoke_t50/{st}/data.json"))
    same = all(a[k] == b[k] for k in ("min_answers", "split_fingerprint", "n_users", "n_evaluated", "n_questions", "test_pairs_hash",
                                      "val_pairs_hash", "answers_by_part", "qq_jaccard", "qq_leaf"))
    bl = json.load(open(f"{R}/{st}/baselines.json"))
    same &= a["min_answers"] == 50 and bl["min_answers"] == 50 and bl["split_fingerprint"] == a["split_fingerprint"]
    for f in ("pairs_test.npz", "pairs_val.npz"):
        za, zb = np.load(f"{R}/{st}/{f}"), np.load(f"{E}/outputs_smoke_t50/{st}/{f}")
        same &= sorted(za.files) == sorted(zb.files) and all(np.array_equal(za[k], zb[k]) for k in za.files)
    ok &= same
    print(st, "prepared files = outputs_smoke_t50's, threshold 50, baselines at 50" if same else "PREPARED FILES DIFFER")
sb = json.load(open(f"{R}/S1/baselines.json"))["baselines"]
ss = json.load(open(f"{E}/outputs_smoke_t50/S1/baselines.json"))["baselines"]
# (BLAS thread counts differ between the two runs: metrics compared to 1e-9, IRT's chosen C exactly)
same_b = sorted(sb) == sorted(ss) and sb["irt"]["refit"]["C"] == ss["irt"]["refit"]["C"] and all(
    abs(sb[k]["refit"]["test"][m] - ss[k]["refit"]["test"][m]) < 1e-9 for k in sb for m in ("acc_student", "acc_pooled", "auc"))
ok &= same_b
print("S1 baselines = outputs_smoke_t50's" if same_b else "S1 BASELINES DIFFER")
print("PIPELINE_OK" if ok else "PIPELINE_FAIL")
PY
cat $L/pipeline_check.log
# peak GPU 1 memory (samples every 2 s; PyTorch keeps its reserved memory): batch A, three HiTER K3 runs with their refits, is the
# largest load GPU 1 sees (batch B: two HiTER K3 + one LightGCN)
awk -F', ' 'BEGIN {m = 0; t = 0} $2 == 1 {if ($3 + 0 > m) m = $3 + 0; t = $4 + 0} END {print "PEAK_MIB " m " TOTAL_MIB " t}' $L/nvsmi.log > $L/pack_peak.txt
cat $L/pack_peak.txt
$PY - <<'PY' > $L/compare.log 2>&1
import glob, json
import numpy as np
KEYS = ("best_epoch", "val", "test", "curve", "epochs_run", "diverged_at_epoch")
ok = True
for old, rel in (("outputs_hiter", "S1/hiter/signed/qq-leaf__t-none/trainonly/K1_lr0.001_l21e-05"),
                 ("outputs_hiter", "S1/hiter/signed/qq-jaccard__t-edge-month/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs_hiter_text", "S1/hiter-tproj/signed/qq-none__t-edge-month/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs", "S1/lightgcn/signed/qq-none__t-loss-month/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs_text", "S1/lightgcn-tpca/signed/qq-text__t-none/trainonly/K1_lr0.01_l20.0001"),
                 ("outputs_text", "S1/lightgcn-tproj/signed/qq-text-jaccard__t-loss-month/trainonly/K1_lr0.001_l21e-05"),
                 ("outputs_hiter_text", "S1/hiter-tpca/signed/qq-text__t-loss-month/trainonly/K1_lr0.001_l20.0001")):
    a, b = json.load(open(f"{old}/{rel}.json")), json.load(open(f"outputs_regress_t50/{rel}.json"))
    same = all(a[k] == b[k] for k in KEYS) and a.get("curvature_c") == b.get("curvature_c") and a["qq_info"] == b["qq_info"]
    same = same and a.get("text_features") == b.get("text_features") and a["split_fingerprint"] == b["split_fingerprint"]
    same = same and "min_answers" not in a and b["min_answers"] == 200 and a["n_evaluated"] == b["n_evaluated"] == 2854
    same = same and np.array_equal(np.load(f"{old}/{rel}.npz")["test_logits"], np.load(f"outputs_regress_t50/{rel}.npz")["test_logits"])
    ok &= same
    print(rel, "BIT-IDENTICAL" if same else "DIFFERENT", a["best_epoch"], b["best_epoch"], a["diverged_at_epoch"], b["diverged_at_epoch"],
          a["test"]["acc_student"], b["test"]["acc_student"])
print("REGRESSION_OK" if ok else "REGRESSION_FAIL")
twin = True
for v, pt in (("S1/hiter-tpca/signed/qq-text__t-loss-month", "K1_lr0.001_l20.0001"), ("S1/lightgcn-tproj/signed/qq-text-jaccard__t-edge-month", "K1_lr0.001_l21e-05")):
    for f in (f"trainonly/{pt}", "refit"):
        a, b = json.load(open(f"outputs_smoke_t50/{v}/{f}.json")), json.load(open(f"outputs_smoke_t50b/{v}/{f}.json"))
        same = all(a[k] == b[k] for k in KEYS) and a.get("curvature_c") == b.get("curvature_c") and np.array_equal(
            np.load(f"outputs_smoke_t50/{v}/{f}.npz")["test_logits"], np.load(f"outputs_smoke_t50b/{v}/{f}.npz")["test_logits"])
        same = same and a["min_answers"] == b["min_answers"] == 50 and a["n_evaluated"] == 4886 and a["test"]["n_students"] == 4886
        twin &= same
        print(v, f, "GPU2 == GPU3" if same else "GPU2 != GPU3", a["best_epoch"], a["val"] and a["val"]["acc_student"], a["test"]["acc_student"],
              a.get("curvature_c"), f"{a['elapsed_s']:.0f}s")
print("GPU_TWIN_OK" if twin else "GPU_TWIN_FAIL")
for root in ("outputs_smoke_t50", "outputs_smoke_t50_pack", "outputs_smoke_t50_lr2"):
    for p in sorted(glob.glob(f"{root}/S1/*/signed/*/trainonly/*.json")) + sorted(glob.glob(f"{root}/S1/*/signed/*/refit.json")):
        r = json.load(open(p))
        print(f"{p}: epochs {r['epochs']} best_epoch {r['best_epoch']} val {r['val'] and round(r['val']['acc_student'], 4)} "
              f"test {r['test']['acc_student']:.4f} diverged {r['diverged_at_epoch']} c {r.get('curvature_c')} {r['elapsed_s']:.0f}s")
PY
cat $L/compare.log
# twins and packed A (grid point + refit): CHECK_OK expected; lr 1e-2 (--no-refit): only missing refits and divergences allowed
for R in $S50 outputs_smoke_t50b outputs_smoke_t50_pack; do
  $PY -I check_records.py $R > $L/check_records_$R.log 2>&1; echo "$R: $(tail -1 $L/check_records_$R.log)"
done
$PY -I check_records.py outputs_smoke_t50_lr2 --all-problems > $L/check_records_lr2.log 2>&1
NOTHER=$(sed -n '/^PROBLEMS:/,$p' $L/check_records_lr2.log | tail -n +2 | grep -v ': missing refit.json$' | grep -vc ': diverged at [0-9]*$')
echo "lr 1e-2 check_records: $(head -1 $L/check_records_lr2.log); problems other than missing refits and divergences: $NOTHER"
[ "$NOTHER" -eq 0 ] && echo "LR2_CHECK_OK" || echo "LR2_CHECK_FAIL"
wait $TP; cat $L/tests_exit.log
tail -3 $L/threshold_results_200.log; cat $L/latex.log
grep -h "^ALL THRESHOLD-50 TESTS PASSED" $L/test_t50_*.log
tail -4 $L/pipeline.log
for f in $L/twin_*.log $L/packed_*.log $L/regress_*.log; do echo "== $f"; tail -2 $f; done
echo "max memory per GPU (MiB):"; awk -F', ' '{if ($3 + 0 > m[$2] + 0) m[$2] = $3 + 0} END {for (k in m) print "  gpu", k, m[k]}' $L/nvsmi.log
kill $MON
echo "== end $(date)"

#!/bin/bash
#SBATCH --job-name=eedi_splitcheck
#SBATCH --account=a0294
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Checks before the given-split run (jobs/split_finish.sbatch: All / filtered, lightgcn-tproj and hiter-tproj, text-jaccard, temporal
# none / loss-month / edge-month, outputs_split/):
# (1) the full test suite on CPU: the 8 old suites and tests/test_t50.py (4 groups) = regression of the shared code at thresholds 200 and
#     50; tests/test_split.py (4 groups: data, train, e2e, regress; regress = the S1 / S2 code paths, check_records.py and tables.py equal
#     the backed-up code before the change);
# (2) GPU regression (GPU 0): five existing grid points rerun with the new code must equal the saved records bit for bit, the temporal
#     variants included: lightgcn-tproj text-jaccard loss-month and hiter-tproj text-jaccard edge-month (threshold 200), the same two
#     models with edge-month / loss-month at threshold 50 (outputs_t50), lightgcn qq-leaf edge-week (threshold 200);
# (3) given split on GPU: hiter-tproj All edge-month and lightgcn-tproj filtered loss-month, grid point (3000 epochs) + refit, each on
#     GPU 2 and on GPU 3 (must be bit-identical); production packing on GPU 1: two HiTER K3 runs on All at once (300 epochs + refit; the
#     peak GPU memory decides 2 or 1 workers per GPU in jobs/split_finish.sbatch); check_records on the smoke folders;
# (4) the pipeline, after the GPU tests: jobs/split_finish.sbatch itself (SPLIT_SMOKE=1) on 2 variants x 12 points of 20 epochs + 2
#     refits in outputs_smoke_split_pipe: run_all.sbatch with PREPARE_ARGS=--given-split and BASELINE_SETTINGS="All filtered", the refit
#     step's linked prepare / baselines claims, check_records CHECK_OK; its prepared files must equal those of outputs_smoke_split;
#     then diag/split_results.py on that root (not a gate).
set -uo pipefail
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node"; exit 1; }
E=/users/onitsure/EEDI; PY=/users/onitsure/venvs/cqa/bin/python; L=$E/logs/splitcheck_$SLURM_JOB_ID
mkdir -p $L; cd $E; export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "== $(date) split check job $SLURM_JOB_ID on $SLURM_JOB_NODELIST partition $SLURM_JOB_PARTITION, logs $L"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 2 > $L/nvsmi.log 2>&1 &
MON=$!
SS=outputs_smoke_split
for R in $SS outputs_smoke_splitb outputs_smoke_split_pack outputs_regress_split outputs_regress_split50 outputs_smoke_split_pipe \
         logs/claims_smoke_split_points logs/claims_smoke_split_refit; do
  # run_eedi skips existing records: leftovers of an earlier check would make the comparisons below meaningless
  if [ -e $R ]; then echo "STALE FOLDER $R: remove it first"; kill $MON; exit 1; fi
done
mkdir -p outputs_regress_split/S1 outputs_regress_split50/S1
for f in pairs_test.npz pairs_val.npz data.json baselines.json; do
  ln -s ../../outputs/S1/$f outputs_regress_split/S1/$f
  ln -s ../../outputs_t50/S1/$f outputs_regress_split50/S1/$f
done
# given-split smoke root: prepare and the baselines of both datasets; the other smoke roots link to its files
taskset -c 128-143 $PY run_eedi.py prepare --given-split --out-root $SS > $L/prepare_smoke.log 2>&1 \
  || { echo "PREPARE FAILED"; cat $L/prepare_smoke.log; kill $MON; exit 1; }
cat $L/prepare_smoke.log
for R in outputs_smoke_splitb outputs_smoke_split_pack; do
  for S in All filtered; do
    mkdir -p $R/$S
    for f in pairs_test.npz pairs_val.npz data.json baselines.json; do ln -s ../../$SS/$S/$f $R/$S/$f; done
  done
done
( OMP_NUM_THREADS=16 taskset -c 128-143 $PY run_eedi.py baselines --setting All --out-root $SS > $L/baselines_smoke.log 2>&1 \
    && OMP_NUM_THREADS=16 taskset -c 128-143 $PY run_eedi.py baselines --setting filtered --out-root $SS >> $L/baselines_smoke.log 2>&1
  echo "baselines exit $?" >> $L/baselines_smoke.log ) &
BP=$!
# (1) tests (16 processes)
TP=""
for g in "metrics 240-247 8" "models 248-255 8" "data 256-263 8" "baselines 264-271 8" "train 272-279 8" "hiter 280-287 8" \
         "text 224-231 8" "hiter_text 160-175 16"; do
  set -- $g
  ( EEDI_THREADS=$3 OMP_NUM_THREADS=$3 taskset -c $2 $PY tests/test_$1.py > $L/test_$1.log 2>&1; echo "test_$1 exit $?" >> $L/tests_exit.log ) &
  TP="$TP $!"
done
for g in "176-191 16 data graphs reuse_data reuse_baselines" "192-207 16 reuse_train" "96-111 16 reuse_models" "208-215 8 e2e"; do
  set -- $g; cores=$1; nt=$2; shift 2; name=$(echo "$@" | tr ' ' '_')
  ( EEDI_THREADS=$nt OMP_NUM_THREADS=$nt taskset -c $cores $PY tests/test_t50.py "$@" > $L/test_t50_$name.log 2>&1; echo "test_t50_$name exit $?" >> $L/tests_exit.log ) &
  TP="$TP $!"
done
for g in "40-47 8 data" "112-127 16 train" "48-55 8 e2e" "56-63 8 regress"; do
  set -- $g
  ( EEDI_THREADS=$2 OMP_NUM_THREADS=$2 taskset -c $1 $PY tests/test_split.py $3 > $L/test_split_$3.log 2>&1; echo "test_split_$3 exit $?" >> $L/tests_exit.log ) &
  TP="$TP $!"
done
# (2) GPU regression (GPU 0)
V="variant --setting S1 --device cuda --threads 8 --no-refit --design signed --layers 1"
RP=""
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 $PY run_eedi.py $V --out-root outputs_regress_split --model lightgcn-tproj --qq text-jaccard --temporal loss-month --lrs 0.001 --l2s 1e-05 > $L/regress_lightgcn_tproj_200.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 8-15 $PY run_eedi.py $V --out-root outputs_regress_split --model hiter-tproj --qq text-jaccard --temporal edge-month --lrs 0.001 --l2s 0.0001 > $L/regress_hiter_tproj_200.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 16-23 $PY run_eedi.py $V --min-answers 50 --out-root outputs_regress_split50 --model lightgcn-tproj --qq text-jaccard --temporal edge-month --lrs 0.001 --l2s 1e-05 > $L/regress_lightgcn_tproj_50.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 24-31 $PY run_eedi.py $V --min-answers 50 --out-root outputs_regress_split50 --model hiter-tproj --qq text-jaccard --temporal loss-month --lrs 0.001 --l2s 0.0001 > $L/regress_hiter_tproj_50.log 2>&1 &
RP="$RP $!"
CUDA_VISIBLE_DEVICES=0 taskset -c 32-39 $PY run_eedi.py $V --out-root outputs_regress_split --model lightgcn --qq leaf --temporal edge-week --lrs 0.01 --l2s 0.0001 > $L/regress_lightgcn_leaf_week.log 2>&1 &
RP="$RP $!"
# (3a) given split, determinism: grid point + refit on GPU 2 and, identically, on GPU 3
S="variant --design signed --qq text-jaccard --device cuda --threads 8 --layers 1 --lrs 0.001"
TW=""
CUDA_VISIBLE_DEVICES=2 taskset -c 144-151 $PY run_eedi.py $S --setting All --model hiter-tproj --temporal edge-month --l2s 0.0001 --out-root $SS > $L/twin_hiter_tproj_a.log 2>&1 &
TW="$TW $!"
CUDA_VISIBLE_DEVICES=2 taskset -c 152-159 $PY run_eedi.py $S --setting filtered --model lightgcn-tproj --temporal loss-month --l2s 1e-05 --out-root $SS > $L/twin_lightgcn_tproj_a.log 2>&1 &
TW="$TW $!"
CUDA_VISIBLE_DEVICES=3 taskset -c 216-223 $PY run_eedi.py $S --setting All --model hiter-tproj --temporal edge-month --l2s 0.0001 --out-root outputs_smoke_splitb > $L/twin_hiter_tproj_b.log 2>&1 &
TW="$TW $!"
CUDA_VISIBLE_DEVICES=3 taskset -c 232-239 $PY run_eedi.py $S --setting filtered --model lightgcn-tproj --temporal loss-month --l2s 1e-05 --out-root outputs_smoke_splitb > $L/twin_lightgcn_tproj_b.log 2>&1 &
TW="$TW $!"
# (3b) production packing on GPU 1 (production cores 72 + 16 w): two HiTER K3 runs on All at once, 300 epochs + refit
P="variant --setting All --design signed --qq text-jaccard --device cuda --threads 8 --epochs 300 --layers 3 --lrs 0.001"
echo "packed start $(date +%T)"
PP=""
CUDA_VISIBLE_DEVICES=1 taskset -c 72-79 $PY run_eedi.py $P --model hiter-tproj --temporal edge-month --l2s 0.0001 --out-root outputs_smoke_split_pack > $L/packed_0.log 2>&1 &
PP="$PP $!"
CUDA_VISIBLE_DEVICES=1 taskset -c 88-95 $PY run_eedi.py $P --model hiter-tproj --temporal loss-month --l2s 1e-05 --out-root outputs_smoke_split_pack > $L/packed_1.log 2>&1 &
PP="$PP $!"
wait $PP; echo "packed done $(date +%T)"
wait $TW; echo "twins done $(date +%T)"
wait $RP; echo "regression runs done $(date +%T)"
wait $BP; tail -1 $L/baselines_smoke.log
# (4) the pipeline (GPUs free now)
echo "pipeline start $(date +%T)"
SPLIT_SMOKE=1 SPLIT_OUT=outputs_smoke_split_pipe SPLIT_TASKS_POINTS=$E/jobs/tasks_split_smoke_points.txt \
  SPLIT_TASKS_REFIT=$E/jobs/tasks_split_smoke_refit.txt SPLIT_CLAIM_POINTS=$E/logs/claims_smoke_split_points \
  SPLIT_CLAIM_REFIT=$E/logs/claims_smoke_split_refit SPLIT_EPOCHS=20 PER_GPU=1 bash jobs/split_finish.sbatch > $L/pipeline.log 2>&1
echo "pipeline exit $? $(date +%T)" | tee -a $L/pipeline.log
$PY - <<'PY' > $L/pipeline_check.log 2>&1
import json, os
import numpy as np
E = "/users/onitsure/EEDI"
CP, CR, R = f"{E}/logs/claims_smoke_split_points", f"{E}/logs/claims_smoke_split_refit", f"{E}/outputs_smoke_split_pipe"
ok = True
for c in ("_prepare", "_baselines_All", "_baselines_filtered"):
    link = os.path.islink(f"{CR}/{c}") and os.path.realpath(f"{CR}/{c}") == os.path.realpath(f"{CP}/{c}")
    once = os.path.exists(f"{CP}/{c}/done") and len(open(f"{CP}/{c}/owner").read().splitlines()) == 1
    ok &= link and once
    print(c, "refit claim = link to the points claim" if link else "NOT A LINK", "| done, one owner" if once else "| NOT DONE ONCE")
ok &= not os.path.exists(f"{CP}/_taken_over") and not os.path.exists(f"{CR}/_taken_over")
ok &= sorted(d for d in os.listdir(R) if not d.startswith("tables")) == ["All", "filtered"]
for st in ("All", "filtered"):
    a, b = json.load(open(f"{R}/{st}/data.json")), json.load(open(f"{E}/outputs_smoke_split/{st}/data.json"))
    same = all(a[k] == b[k] for k in ("split", "data_path", "data_md5", "min_answers", "split_fingerprint", "n_users", "n_evaluated",
                                      "n_questions", "n_students_without_val", "test_pairs_hash", "val_pairs_hash", "answers_by_part",
                                      "answers_later_than_reference", "qq_jaccard", "qq_leaf"))
    bl = json.load(open(f"{R}/{st}/baselines.json"))
    same &= a["split"] == "given" and bl["split"] == "given" and bl["split_fingerprint"] == a["split_fingerprint"]
    for f in ("pairs_test.npz", "pairs_val.npz"):
        za, zb = np.load(f"{R}/{st}/{f}"), np.load(f"{E}/outputs_smoke_split/{st}/{f}")
        same &= sorted(za.files) == sorted(zb.files) and all(np.array_equal(za[k], zb[k]) for k in za.files)
    sb, ss = bl["baselines"], json.load(open(f"{E}/outputs_smoke_split/{st}/baselines.json"))["baselines"]
    # (BLAS thread counts differ between the two runs: metrics compared to 1e-9, IRT's chosen C exactly)
    same &= sorted(sb) == sorted(ss) and sb["irt"]["refit"]["C"] == ss["irt"]["refit"]["C"] and all(
        abs(sb[k]["refit"]["test"][m] - ss[k]["refit"]["test"][m]) < 1e-9 for k in sb for m in ("acc_student", "acc_pooled", "auc"))
    ok &= same
    print(st, "prepared files and baselines = outputs_smoke_split's, split given" if same else "PREPARED FILES / BASELINES DIFFER")
print("PIPELINE_OK" if ok else "PIPELINE_FAIL")
PY
cat $L/pipeline_check.log
# the results script on the pipeline's smoke root (its 2 variants; not a gate: it only reads the records)
OMP_NUM_THREADS=16 $PY diag/split_results.py --root outputs_smoke_split_pipe --epochs 20 --found --out $L/split_results_smoke.json \
  > $L/split_results_smoke.log 2>&1 && echo "SPLIT_RESULTS_SMOKE_OK" >> $L/split_results_smoke.log
tail -3 $L/split_results_smoke.log
# peak GPU 1 memory (samples every 2 s; PyTorch keeps its reserved memory): two HiTER K3 runs on All with their refits
awk -F', ' 'BEGIN {m = 0; t = 0} $2 == 1 {if ($3 + 0 > m) m = $3 + 0; t = $4 + 0} END {print "PEAK_MIB " m " TOTAL_MIB " t}' $L/nvsmi.log > $L/pack_peak.txt
cat $L/pack_peak.txt
$PY - <<'PY' > $L/compare.log 2>&1
import glob, json
import numpy as np
KEYS = ("best_epoch", "val", "test", "curve", "epochs_run", "diverged_at_epoch")
ok = True
for old, new, rel in (("outputs_text", "outputs_regress_split", "S1/lightgcn-tproj/signed/qq-text-jaccard__t-loss-month/trainonly/K1_lr0.001_l21e-05"),
                      ("outputs_hiter_text", "outputs_regress_split", "S1/hiter-tproj/signed/qq-text-jaccard__t-edge-month/trainonly/K1_lr0.001_l20.0001"),
                      ("outputs_t50", "outputs_regress_split50", "S1/lightgcn-tproj/signed/qq-text-jaccard__t-edge-month/trainonly/K1_lr0.001_l21e-05"),
                      ("outputs_t50", "outputs_regress_split50", "S1/hiter-tproj/signed/qq-text-jaccard__t-loss-month/trainonly/K1_lr0.001_l20.0001"),
                      ("outputs", "outputs_regress_split", "S1/lightgcn/signed/qq-leaf__t-edge-week/trainonly/K1_lr0.01_l20.0001")):
    a, b = json.load(open(f"{old}/{rel}.json")), json.load(open(f"{new}/{rel}.json"))
    same = all(a[k] == b[k] for k in KEYS) and a.get("curvature_c") == b.get("curvature_c") and a["qq_info"] == b["qq_info"]
    same = same and a.get("text_features") == b.get("text_features") and a["split_fingerprint"] == b["split_fingerprint"]
    same = same and a.get("min_answers", 200) == b["min_answers"] and a["n_evaluated"] == b["n_evaluated"] and "split" not in b
    same = same and (b["data_path"], b["data_md5"]) == (a["data_path"], a["data_md5"])
    same = same and np.array_equal(np.load(f"{old}/{rel}.npz")["test_logits"], np.load(f"{new}/{rel}.npz")["test_logits"])
    ok &= same
    print(old, rel, "BIT-IDENTICAL" if same else "DIFFERENT", a["best_epoch"], b["best_epoch"], a["test"]["acc_student"], b["test"]["acc_student"],
          f"{b['elapsed_s']:.0f}s")
print("REGRESSION_OK" if ok else "REGRESSION_FAIL")
twin = True
N = {"All": 4918, "filtered": 2575}
for v, pt in (("All/hiter-tproj/signed/qq-text-jaccard__t-edge-month", "K1_lr0.001_l20.0001"),
              ("filtered/lightgcn-tproj/signed/qq-text-jaccard__t-loss-month", "K1_lr0.001_l21e-05")):
    st = v.split("/")[0]
    for f in (f"trainonly/{pt}", "refit"):
        a, b = json.load(open(f"outputs_smoke_split/{v}/{f}.json")), json.load(open(f"outputs_smoke_splitb/{v}/{f}.json"))
        same = all(a[k] == b[k] for k in KEYS) and a.get("curvature_c") == b.get("curvature_c") and np.array_equal(
            np.load(f"outputs_smoke_split/{v}/{f}.npz")["test_logits"], np.load(f"outputs_smoke_splitb/{v}/{f}.npz")["test_logits"])
        same = same and a["split"] == b["split"] == "given" and a["recency_clip"] is True and a["n_evaluated"] == N[st]
        pt_rec = json.load(open(f"outputs_smoke_split/{v}/trainonly/{pt}.json"))
        same = same and a["test"]["n_students"] == N[st] and a["epochs"] == (pt_rec["best_epoch"] + 1 if f == "refit" else 3000)
        twin &= same
        print(v, f, "GPU2 == GPU3" if same else "GPU2 != GPU3", a["epochs"], a["best_epoch"], a["val"] and a["val"]["acc_student"],
              a["test"]["acc_student"], a.get("curvature_c"), f"{a['elapsed_s']:.0f}s / {b['elapsed_s']:.0f}s")
print("GPU_TWIN_OK" if twin else "GPU_TWIN_FAIL")
for root in ("outputs_smoke_split_pack",):
    for p in sorted(glob.glob(f"{root}/*/*/signed/*/trainonly/*.json")) + sorted(glob.glob(f"{root}/*/*/signed/*/refit.json")):
        r = json.load(open(p))
        print(f"{p}: epochs {r['epochs']} best_epoch {r['best_epoch']} val {r['val'] and round(r['val']['acc_student'], 4)} "
              f"test {r['test']['acc_student']:.4f} diverged {r['diverged_at_epoch']} c {r.get('curvature_c')} {r['elapsed_s']:.0f}s")
PY
cat $L/compare.log
for R in $SS outputs_smoke_splitb outputs_smoke_split_pack; do
  $PY -I check_records.py $R > $L/check_records_$R.log 2>&1; echo "$R: $(tail -1 $L/check_records_$R.log)"
done
wait $TP; cat $L/tests_exit.log
grep -h "^ALL " $L/test_*.log
tail -4 $L/pipeline.log
for f in $L/twin_*.log $L/packed_*.log $L/regress_*.log; do echo "== $f"; tail -2 $f; done
echo "max memory per GPU (MiB):"; awk -F', ' '{if ($3 + 0 > m[$2] + 0) m[$2] = $3 + 0} END {for (k in m) print "  gpu", k, m[k]}' $L/nvsmi.log
kill $MON
echo "== end $(date)"

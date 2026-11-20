#!/bin/bash
#SBATCH --job-name=eedi_check
#SBATCH --account=a0294
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Tests, timing and smoke run of ~/EEDI on one whole node. Writes only under ~/EEDI/{logs,outputs_timing,outputs_smoke}.
#   CPU: tests/test_{metrics,models,data,baselines,train}.py on separate core ranges.
#   Timing (400 epochs, K = 3, S2, signed, qq-leaf, t-edge-week, one grid point, no refit): LightGCN and JGCF on GPU 0 / 1, the LightGCN run
#     again on GPU 2 (GPU reproducibility), four different runs sharing GPU 3, LightGCN and JGCF on CPU (8 threads each).
#   Smoke: prepare + baselines + all 120 variants with 3 epochs and 2 grid points (selection + refit exercised), then check_records.py.
set -uo pipefail
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node: $(env -u OMP_NUM_THREADS nproc) cpus"; exit 1; }
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
L=$E/logs/check_$SLURM_JOB_ID
mkdir -p $L
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
cd $E
echo "node $(hostname) start $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
$PY -c "import sys, torch, torch_geometric, pandas, numpy, sklearn; print(sys.version.split()[0], torch.__version__, torch_geometric.__version__, pandas.__version__, numpy.__version__, sklearn.__version__, torch.cuda.device_count())"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 15 > $L/nvsmi.log 2>&1 &
MON=$!

# ---- tests (CPU)
taskset -c 16-31 bash -c "$PY tests/test_metrics.py && $PY tests/test_models.py" > $L/test_metrics_models.log 2>&1 &  T1=$!
taskset -c 32-47 $PY tests/test_data.py > $L/test_data.log 2>&1 &                                                    T2=$!
taskset -c 48-63 $PY tests/test_baselines.py > $L/test_baselines.log 2>&1 &                                          T3=$!
taskset -c 88-119 env EEDI_THREADS=32 $PY tests/test_train.py > $L/test_train.log 2>&1 &                             T4=$!

# ---- prepare the timing and smoke roots (pairs files, data summary)
for R in outputs_timing outputs_timing_repeat outputs_timing_shared outputs_timing_cpu outputs_smoke; do
  $PY run_eedi.py prepare --out-root $R > $L/prepare_$R.log 2>&1 || echo "PREPARE_FAIL $R"
done
cat $L/prepare_outputs_smoke.log

# ---- timing
V="--setting S2 --design signed --qq leaf --temporal edge-week --layers 3 --lrs 1e-3 --l2s 1e-4 --no-refit"
W="--layers 3 --lrs 1e-3 --l2s 1e-4 --no-refit"
gpu() {  # k root model [variant args]
  local k=$1 root=$2 model=$3; shift 3
  CUDA_VISIBLE_DEVICES=$k numactl --cpunodebind=$k --membind=$k /usr/bin/time -f "elapsed %e s, max RSS %M KB" \
    $PY run_eedi.py variant --device cuda --threads 8 --out-root $root --model $model "$@"
}
gpu 0 outputs_timing lightgcn $V > $L/time_gpu0_lightgcn.log 2>&1 &                     G0=$!
gpu 1 outputs_timing jgcf $V > $L/time_gpu1_jgcf.log 2>&1 &                             G1=$!
gpu 2 outputs_timing_repeat lightgcn $V > $L/time_gpu2_lightgcn_repeat.log 2>&1 &      G2=$!
gpu 3 outputs_timing_shared lightgcn --setting S2 --design unsigned --qq none --temporal none $W > $L/time_gpu3_a.log 2>&1 &          G3a=$!
gpu 3 outputs_timing_shared jgcf --setting S2 --design unsigned --qq none --temporal none $W > $L/time_gpu3_b.log 2>&1 &              G3b=$!
gpu 3 outputs_timing_shared lightgcn --setting S2 --design signed --qq jaccard --temporal loss-month $W > $L/time_gpu3_c.log 2>&1 &   G3c=$!
gpu 3 outputs_timing_shared jgcf --setting S2 --design signed --qq jaccard --temporal loss-month $W > $L/time_gpu3_d.log 2>&1 &       G3d=$!
taskset -c 120-127 /usr/bin/time -f "elapsed %e s, max RSS %M KB" timeout 3600 $PY run_eedi.py variant --device cpu --threads 8 \
  --out-root outputs_timing_cpu --model lightgcn $V > $L/time_cpu_lightgcn.log 2>&1 &   C0=$!
taskset -c 128-135 /usr/bin/time -f "elapsed %e s, max RSS %M KB" timeout 3600 $PY run_eedi.py variant --device cpu --threads 8 \
  --out-root outputs_timing_cpu --model jgcf $V > $L/time_cpu_jgcf.log 2>&1 &           C1=$!

# ---- smoke: all 120 variants, 3 epochs, 2 grid points, with refit
( $PY run_eedi.py baselines --setting S1 --out-root outputs_smoke && $PY run_eedi.py baselines --setting S2 --out-root outputs_smoke ) > $L/smoke_baselines.log 2>&1
$PY run_eedi.py list-variants | taskset -c 160-215 xargs -P 14 -I{} sh -c \
  "$PY run_eedi.py variant {} --device cpu --threads 4 --out-root outputs_smoke --epochs 3 --layers 1 2 --lrs 1e-2 --l2s 1e-4 || echo SMOKE_FAIL {}" \
  > $L/smoke_variants.log 2>&1
grep -c REFIT $L/smoke_variants.log; grep SMOKE_FAIL $L/smoke_variants.log || echo "no smoke failures"
$PY -I check_records.py outputs_smoke > $L/check_smoke.log 2>&1; tail -3 $L/check_smoke.log

wait $T1 $T2 $T3 $T4
for f in $L/test_*.log; do echo "== $f"; tail -2 $f; done
wait $G0 $G1 $G2 $G3a $G3b $G3c $G3d $C0 $C1
for f in $L/time_*.log; do echo "== $f"; grep -E "K3_|elapsed|Error|error" $f | tail -3; done
$PY - <<'EOF'
import numpy as np, glob
a = glob.glob("/users/onitsure/EEDI/outputs_timing/S2/lightgcn/signed/qq-leaf__t-edge-week/trainonly/*.npz")
b = glob.glob("/users/onitsure/EEDI/outputs_timing_repeat/S2/lightgcn/signed/qq-leaf__t-edge-week/trainonly/*.npz")
c = glob.glob("/users/onitsure/EEDI/outputs_timing_cpu/S2/lightgcn/signed/qq-leaf__t-edge-week/trainonly/*.npz")
if a and b:
    x, y = np.load(a[0])["test_logits"], np.load(b[0])["test_logits"]
    print("GPU repeat: identical logits" if np.array_equal(x, y) else f"GPU repeat differs: max |diff| {np.abs(x-y).max():.3g}")
if a and c:
    x, y = np.load(a[0])["test_logits"], np.load(c[0])["test_logits"]
    print(f"GPU vs CPU: max |diff| {np.abs(x-y).max():.3g}")
EOF
kill $MON
echo "end $(date)"

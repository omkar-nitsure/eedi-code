#!/bin/bash
# Login-node helper of the threshold-50 run, so the run finishes without anyone logged in. Waits for step 3 of jobs/t50_finish.sbatch
# (diag/threshold_results.py -> diag/t50_results.json, marked by logs/claims_t50_refit/_finish/done), then
#   1. writes report/eedi_results_tables_t50.tex (diag/make_latex_tables.py --root outputs_t50 --results diag/t50_results.json) and
#      checks that a second run writes the same file, byte for byte
#   2. compiles it with tectonic in logs/t50_tables_build/ and copies the pdf to report/eedi_results_tables_t50.pdf
# If the job that started step 3 ended without finishing it (killed at its time limit or preempted; its log then has no
# "threshold_results.py exit" line), step 3 is run here, the same command. If step 3 failed (exit != 0), nothing is written.
# Never touches report/eedi_results_tables.tex/.pdf. Log: logs/t50_after.log. Gives up after 36 h.
# Usage: nohup setsid bash jobs/t50_after.sh >> logs/t50_after.log 2>&1 < /dev/null &
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
TEC=/users/onitsure/miniconda3/envs/tectonic/bin/tectonic
F=$E/logs/claims_t50_refit/_finish
B=$E/logs/t50_tables_build
TEX=$E/report/eedi_results_tables_t50.tex
PDF=$E/report/eedi_results_tables_t50.pdf
cd "$E" || exit 1
T_END=$(( $(date +%s) + 36 * 3600 ))
echo "== $(date) t50_after on $(hostname): waiting for $F/done"
while [ ! -e "$F/done" ]; do
  [ "$(date +%s)" -ge "$T_END" ] && { echo "$(date +%T) gave up after 36 h"; exit 1; }
  if [ -s "$F/owner" ]; then
    J=$(tail -1 "$F/owner" | awk '{print $1}')
    if [ -z "$(squeue -h -j "$J" -o %i 2>/dev/null)" ] && [ ! -e "$F/done" ]; then  # the step-3 job has ended
      L=$(ls "$E"/logs/eedi_t50_*_"$J".out 2>/dev/null | head -1)
      if [ -n "$L" ] && grep -q "^threshold_results.py exit [1-9]" "$L"; then
        echo "$(date +%T) step 3 FAILED in job $J ($L, $F/t50_results.log): no tables written"; exit 1
      fi
      echo "$(date +%T) job $J ended without finishing step 3 (log $L): running it here"
      cp -p "$F/t50_results.log" "$F/t50_results_job$J.log" 2>/dev/null
      echo "login $(hostname) $(date +%FT%T)" >> "$F/owner"
      PYTHONUNBUFFERED=1 nice $PY diag/threshold_results.py --root outputs_t50 --min-answers 50 --out diag/t50_results.json \
        > "$F/t50_results.log" 2>&1
      R=$?
      echo "$(date +%T) threshold_results.py exit $R (log $F/t50_results.log)"
      [ "$R" -eq 0 ] || { echo "step 3 FAILED: no tables written"; exit 1; }
      touch "$F/done"
      break
    fi
  fi
  sleep 120
done
echo "$(date +%T) step 3 done:"; tail -4 "$F/t50_results.log"
mkdir -p "$B" || exit 1
nice $PY diag/make_latex_tables.py --root outputs_t50 --results diag/t50_results.json --out "$B/eedi_results_tables_t50.tex" \
  > "$B/make1.log" 2>&1 || { echo "make_latex_tables FAILED (log $B/make1.log)"; cat "$B/make1.log"; exit 1; }
nice $PY diag/make_latex_tables.py --root outputs_t50 --results diag/t50_results.json --out "$B/again.tex" > "$B/make2.log" 2>&1 \
  && cmp "$B/eedi_results_tables_t50.tex" "$B/again.tex" || { echo "second make_latex_tables run differs or failed"; exit 1; }
echo "$(date +%T) tables written twice, identical"
( cd "$B" && $TEC --keep-logs eedi_results_tables_t50.tex > tectonic.out 2>&1 ) \
  || { echo "tectonic FAILED (log $B/tectonic.out)"; tail -20 "$B/tectonic.out"; exit 1; }
cp -p "$B/eedi_results_tables_t50.tex" "$TEX" && cp -p "$B/eedi_results_tables_t50.pdf" "$PDF" || { echo "copy to report/ FAILED"; exit 1; }
cmp "$TEX" "$B/eedi_results_tables_t50.tex" && cmp "$PDF" "$B/eedi_results_tables_t50.pdf" || { echo "copy check FAILED"; exit 1; }
echo "$(date +%T) written $TEX and $PDF; LaTeX warnings:"
grep -n -i -E 'overfull|underfull|warning|error' "$B/eedi_results_tables_t50.log" "$B/tectonic.out" | head -20
echo "== T50_AFTER_OK $(date)"

#!/bin/bash
# Login-node helper of the given-split run, so the run finishes without anyone logged in. Waits for step 3 of jobs/split_finish.sbatch
# (check_records on outputs_split, marked by logs/claims_split_refit/_finish/done), then
#   1. diag/split_results.py --root outputs_split -> diag/split_results.json (all record checks, paired comparisons)
#   2. report/eedi_results_tables_split.tex (diag/make_latex_split.py), checked to be written identically by a second run
#   3. compiles it with tectonic in logs/split_tables_build/ and copies the pdf to report/eedi_results_tables_split.pdf
# If the job that started step 3 ended without finishing it (killed at its time limit or preempted: no "check_records exit" line in its
# log), step 3 is run here, the same command and acceptance rule. If anything fails, nothing is written to report/.
# Never touches report/eedi_results_tables.tex/.pdf or report/eedi_results_tables_t50.*. Log: logs/split_after.log. Gives up after 36 h.
# Usage: nohup setsid bash jobs/split_after.sh >> logs/split_after.log 2>&1 < /dev/null &
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
TEC=/users/onitsure/miniconda3/envs/tectonic/bin/tectonic
F=$E/logs/claims_split_refit/_finish
B=$E/logs/split_tables_build
TEX=$E/report/eedi_results_tables_split.tex
PDF=$E/report/eedi_results_tables_split.pdf
cd "$E" || exit 1
T_END=$(( $(date +%s) + 36 * 3600 ))
echo "== $(date) split_after on $(hostname): waiting for $F/done"
while [ ! -e "$F/done" ]; do
  [ "$(date +%s)" -ge "$T_END" ] && { echo "$(date +%T) gave up after 36 h"; exit 1; }
  if [ -s "$F/owner" ]; then
    J=$(tail -1 "$F/owner" | awk '{print $1}')
    if [ -z "$(squeue -h -j "$J" -o %i 2>/dev/null)" ] && [ ! -e "$F/done" ]; then  # the step-3 job has ended
      L=$(ls "$E"/logs/eedi_split_*_"$J".out 2>/dev/null | head -1)
      if [ -n "$L" ] && grep -q "^== step 3 FAILED" "$L"; then
        echo "$(date +%T) step 3 FAILED in job $J ($L, $F/check_records.log): nothing written"; exit 1
      fi
      echo "$(date +%T) job $J ended without finishing step 3 (log $L): running it here"
      echo "login $(hostname) $(date +%FT%T)" >> "$F/owner"
      nice $PY -I check_records.py outputs_split --expect-full --expect-epochs 3000 --all-problems > "$F/check_records.log" 2>&1
      R1=$?
      NREC=$(head -1 "$F/check_records.log")
      NDIV=$(sed -n '/^PROBLEMS:/,$p' "$F/check_records.log" | tail -n +2 | grep -c ': diverged at [0-9]*$')
      NNOT=$(sed -n '/^PROBLEMS:/,$p' "$F/check_records.log" | tail -n +2 | grep -c ': not 3000 epochs$')
      NOTHER=$(sed -n '/^PROBLEMS:/,$p' "$F/check_records.log" | tail -n +2 | grep -Evc ': (diverged at [0-9]+|not 3000 epochs)$')
      echo "$(date +%T) check_records exit $R1: $NREC; diverged grid points $NDIV ('not 3000 epochs' lines $NNOT); other problems $NOTHER"
      [ "$NREC" = "12 variants, 156 records checked" ] && [ "$NOTHER" -eq 0 ] && [ "$NNOT" -eq "$NDIV" ] && { [ "$R1" -eq 0 ] || [ "$NDIV" -gt 0 ]; } \
        || { echo "step 3 FAILED: nothing written"; exit 1; }
      touch "$F/done"
      break
    fi
  fi
  sleep 120
done
echo "$(date +%T) step 3 done"
mkdir -p "$B" || exit 1
PYTHONUNBUFFERED=1 nice $PY diag/split_results.py --root outputs_split --out "$B/split_results.json" > "$B/split_results.log" 2>&1 \
  || { echo "split_results.py FAILED (log $B/split_results.log)"; tail -30 "$B/split_results.log"; exit 1; }
tail -3 "$B/split_results.log"
cp -p "$B/split_results.json" diag/split_results.json && cp -p "$B/split_results.log" diag/split_results.log || { echo "copy FAILED"; exit 1; }
nice $PY diag/make_latex_split.py --root outputs_split --results diag/split_results.json --out "$B/eedi_results_tables_split.tex" \
  > "$B/make1.log" 2>&1 || { echo "make_latex_split FAILED (log $B/make1.log)"; cat "$B/make1.log"; exit 1; }
nice $PY diag/make_latex_split.py --root outputs_split --results diag/split_results.json --out "$B/again.tex" > "$B/make2.log" 2>&1 \
  && cmp "$B/eedi_results_tables_split.tex" "$B/again.tex" || { echo "second make_latex_split run differs or failed"; exit 1; }
echo "$(date +%T) tables written twice, identical"
( cd "$B" && $TEC --keep-logs eedi_results_tables_split.tex > tectonic.out 2>&1 ) \
  || { echo "tectonic FAILED (log $B/tectonic.out)"; tail -20 "$B/tectonic.out"; exit 1; }
cp -p "$B/eedi_results_tables_split.tex" "$TEX" && cp -p "$B/eedi_results_tables_split.pdf" "$PDF" || { echo "copy to report/ FAILED"; exit 1; }
cmp "$TEX" "$B/eedi_results_tables_split.tex" && cmp "$PDF" "$B/eedi_results_tables_split.pdf" || { echo "copy check FAILED"; exit 1; }
echo "$(date +%T) written $TEX and $PDF; LaTeX warnings:"
grep -n -i -E 'overfull|underfull|warning|error' "$B/eedi_results_tables_split.log" "$B/tectonic.out" | head -20
echo "== SPLIT_AFTER_OK $(date)"

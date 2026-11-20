# Claim helpers of the full run (sourced by jobs/run_all.sbatch and jobs/node_workers.sh; needs CLAIM and the Slurm environment).
#
# A claim is the directory $CLAIM/<name>, made with an atomic mkdir; it is never removed while the task is open. Its file `owner` starts
# with the owning job incarnation "<job id>.<restart count>"; the file `done` marks success. A claim without `done` whose incarnation no
# longer runs (the job ended, is completing, timed out, was preempted or requeued) is taken over: the taker holds the lock directory
# $CLAIM/_lock_<name> (atomic mkdir), checks that the owner is unchanged, and rewrites the owner file in place (atomic rename); the old
# owner line is kept in $CLAIM/_taken_over/. A variant taken over resumes at its first unfinished grid point (run_eedi.py skips them).
# (v1 moved the claim directory aside and re-created it; with 64 workers starting at once that raced and let up to 3 workers run the
#  same variant - harmless for the results, which are bit-deterministic with atomic writes, but wasted GPU time. Job 3974605.)
# try_claim sets CLAIM_LINE = the owner line it wrote, so a worker can check later that the claim is still its own.

ME="${SLURM_JOB_ID}.${SLURM_RESTART_COUNT:-0}"
CLAIM_LINE=""

owner_alive() {  # $1 = "<job id>[.<restart count>]"; success if that incarnation may still be running
  local j r st rs
  case "$1" in *.*) j=${1%%.*}; r=${1#*.} ;; *) j=$1; r=0 ;; esac
  if [ "$j" = "$SLURM_JOB_ID" ]; then [ "$r" = "${SLURM_RESTART_COUNT:-0}" ]; return; fi
  st=$(squeue -h -j "$j" -o %T 2>/dev/null </dev/null | head -1)
  if [ -n "$st" ]; then
    case "$st" in
      PENDING|REQUEUED|REQUEUE_HOLD|REQUEUE_FED|PREEMPTED|COMPLETING|COMPLETED|CANCELLED|FAILED|TIMEOUT|NODE_FAIL|BOOT_FAIL|DEADLINE|OUT_OF_MEMORY|SPECIAL_EXIT)
        return 1 ;;
    esac
    # running (or configuring, ...): alive unless it has restarted since it made the claim
    rs=$(scontrol show job "$j" 2>/dev/null </dev/null | grep -o 'Restarts=[0-9]*' | head -1 | cut -d= -f2)
    [ -z "$rs" ] || [ "$rs" = "$r" ]
    return
  fi
  # not in squeue (ended long enough ago, or the controller did not answer): trust only a state recorded by sacct
  st=$(sacct -n -X -j "$j" -o State%30 2>/dev/null </dev/null | head -1 | tr -d ' ')
  case "$st" in
    COMPLETED*|CANCELLED*|FAILED*|TIMEOUT*|PREEMPTED*|NODE_FAIL*|BOOT_FAIL*|DEADLINE*|OUT_OF_ME*|REQUEUED*|PENDING*) return 1 ;;
  esac
  return 0                                                  # unknown: assume alive
}

try_claim() {  # $1 = claim name, $2 = description; success if this incarnation now owns the claim
  local c="$CLAIM/$1" lk="$CLAIM/_lock_$1" o line ok=1
  [ -e "$c/done" ] && return 1
  line="$ME $(date +%FT%T) $2"
  if mkdir "$c" 2>/dev/null; then
    echo "$line" > "$c/owner"
    CLAIM_LINE="$line"
    return 0
  fi
  o=$(head -n 1 "$c/owner" 2>/dev/null | cut -d' ' -f1)
  if [ -z "$o" ]; then
    [ -n "$(find "$c" -maxdepth 0 -mmin +10 2>/dev/null)" ] || return 1     # no owner yet: a claim being made right now
  elif owner_alive "$o"; then
    return 1
  fi
  if ! mkdir "$lk" 2>/dev/null; then                                         # another worker is taking it over
    if [ -n "$(find "$lk" -maxdepth 0 -mmin +10 2>/dev/null)" ]; then        # a lock left by a dead taker: move it aside
      mkdir -p "$CLAIM/_taken_over"
      mv -T "$lk" "$CLAIM/_taken_over/lock_$1.$(date +%s%N).$$" 2>/dev/null
    fi
    return 1
  fi
  if [ ! -e "$c/done" ] && [ "$(head -n 1 "$c/owner" 2>/dev/null | cut -d' ' -f1)" = "$o" ]; then
    mkdir -p "$CLAIM/_taken_over"
    cp "$c/owner" "$CLAIM/_taken_over/$1.$(date +%s%N).$$" 2>/dev/null
    line="$line (taken over from ${o:-unknown})"
    echo "$line" > "$c/owner.tmp.$$" && mv -f "$c/owner.tmp.$$" "$c/owner" && ok=0
  fi
  rmdir "$lk" 2>/dev/null
  [ "$ok" -eq 0 ] && CLAIM_LINE="$line"
  return "$ok"
}

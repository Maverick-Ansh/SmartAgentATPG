#!/bin/bash
# Stage 14 bench on a Kaggle box: one single-thread process per job, P at a time.
#   JOBLIST="<circuit> <shard> <source> [adapted ckpt]" P=4 [EXTRA="--flow gates --records stage14"]
#     bash box/stage14_jobs.sh <tag> <faults-from|auto> <methods...>
# faults-from "auto" = u_r8 for r8 circuits, u_iscas otherwise. A job with an adapted ckpt
# waits (<= 3 h) for that file's .done marker. Failures -> logs14/<tag>_fail.txt.
TAG=$1; FROM=$2; shift 2
export METHODS="$*" TAG FROM EXTRA
cd /kaggle/working/SmartAgentATPG/prototype
export PATH=/root/oss-cad-suite/bin:$PATH
mkdir -p /kaggle/working/logs14
one() {
  local c=$1 s=$2 src=$3 ck=$4 from=$FROM extra=""
  [ "$from" = auto ] && { [ "$src" = r8 ] && from=u_r8 || from=u_iscas; }
  if [ -n "$ck" ]; then
    for i in $(seq 1080); do [ -f "$ck.done" ] && break; sleep 10; done
    [ -f "$ck.done" ] || { echo "NOCKPT $c $s" >> /kaggle/working/logs14/${TAG}_fail.txt; return; }
    extra="--adapted $ck"
  fi
  local log=/kaggle/working/logs14/${TAG}_${c}_${s/\//of}.log
  python scripts/stage14_bench.py --circuit "$c" --source "$src" --shard "$s" --faults-from "$from" \
    --tag "$TAG" --methods $METHODS $extra $EXTRA > "$log" 2>&1 || echo "FAIL $c $s" >> /kaggle/working/logs14/${TAG}_fail.txt
}
export -f one
echo "$JOBLIST" | xargs -P ${P:-4} -L 1 bash -c 'one "$0" "$1" "$2" "$3"'
echo "JOBS14_DONE $TAG $(date -u +%FT%T)" >> /kaggle/working/logs14/${TAG}_done.txt

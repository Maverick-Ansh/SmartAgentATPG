#!/bin/bash
# Stage 7 job-queue worker (Kaggle box).
#
#   setsid nohup bash box/worker.sh <gpu> <name> [pattern] &
#
# Jobs are files $Q/<id>.job (bash). A worker claims a job with `mkdir
# $Q/<id>.claim` (atomic), runs it with CUDA_VISIBLE_DEVICES=<gpu>, and writes
# $Q/<id>.done holding the exit code. A job runs only when every id on its
# `# needs: a b ...` line has a .done file holding 0. The exit code is forced
# to 99 when the log shows a Python traceback or a CUDA out-of-memory error,
# so a crashed trainer can never look finished. [pattern] restricts the worker
# to job ids matching that grep pattern. `touch $Q/STOP` ends every worker
# after its current job.
GPU=$1; NAME=$2; PAT=${3:-.}
Q=${Q:-/kaggle/working/q}
LOG=${LOG:-/kaggle/working/logs7}   # Stage 8: Q=/kaggle/working/q8 LOG=/kaggle/working/logs8
mkdir -p $Q $LOG
cd /kaggle/working/SmartAgentATPG/prototype
export PATH=/root/oss-cad-suite/bin:$PATH
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
ready() {
  local deps
  deps=$(grep -m1 '^# needs:' "$1" | cut -d: -f2-)
  for d in $deps; do
    [ -f $Q/$d.done ] || return 1
    [ "$(cat $Q/$d.done)" = 0 ] || return 1
  done
  return 0
}
while true; do
  [ -f $Q/STOP ] && exit 0
  ran=0
  for j in $(ls $Q/*.job 2>/dev/null | sort); do
    id=$(basename $j .job)
    echo "$id" | grep -q -- "$PAT" || continue
    [ -e $Q/$id.claim ] && continue
    ready $j || continue
    mkdir $Q/$id.claim 2>/dev/null || continue
    echo "$(date -u +%FT%T) $NAME start $id" >> $LOG/worker.txt
    bash $j > $LOG/$id.txt 2>&1
    rc=$?
    if grep -q -E '^Traceback|OutOfMemoryError|CUDA out of memory' $LOG/$id.txt; then rc=99; fi
    echo $rc > $Q/$id.done
    echo "$(date -u +%FT%T) $NAME end $id rc=$rc" >> $LOG/worker.txt
    ran=1
    break
  done
  [ $ran = 1 ] || sleep 30
done

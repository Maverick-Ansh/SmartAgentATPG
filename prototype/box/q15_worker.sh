#!/bin/bash
# Stage 15-18 job queue worker: bash box/q15_worker.sh <name> [pattern]
# Runs every /kaggle/working/q15/*.job (name order = priority) whose name matches [pattern]
# (grep -E, default: everything), claimed with mkdir so two workers never run the same job.
# Each job is a bash file run with `set -e`; rc -> <job>.done. Polls every 30 s for new jobs
# (box/feeder15.sh copies them from main), stops when /tmp/stop_q15 exists.
NAME=$1; PAT=${2:-.}
Q=/kaggle/working/q15; L=/kaggle/working/logs15
mkdir -p $Q $L
cd /kaggle/working/SmartAgentATPG/prototype
export PATH=/root/oss-cad-suite/bin:$PATH PYTHONHASHSEED=0
while [ ! -f /tmp/stop_q15 ]; do
  ran=0
  for j in $(ls $Q/*.job 2>/dev/null | sort); do
    id=$(basename $j .job)
    echo "$id" | grep -qE "$PAT" || continue
    [ -f $Q/$id.done ] && continue
    # a job may name prerequisites: "# needs: <id> <id> ..." (all must be done with rc 0)
    needs=$(sed -n 's/^# needs: //p' $j)
    ok=1
    for n in $needs; do [ "$(cat $Q/$n.done 2>/dev/null)" = "0" ] || ok=0; done
    [ $ok = 1 ] || continue
    mkdir $Q/$id.claim 2>/dev/null || continue
    echo "$(date -u +%FT%T) $NAME start $id" >> $L/worker.txt
    bash -e $j > $L/job_$id.log 2>&1
    rc=$?
    echo $rc > $Q/$id.done
    echo "$(date -u +%FT%T) $NAME end $id rc=$rc" >> $L/worker.txt
    ran=1
    break
  done
  [ $ran = 1 ] || sleep 30
done
echo "$(date -u +%FT%T) $NAME stopped" >> $L/worker.txt

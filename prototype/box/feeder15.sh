#!/bin/bash
# Every 60 s: fetch main, update code only (scripts, src, tests, box), and copy each new
# box/jobs15/<id>.job into the queue. A fed job file is never overwritten (a changed job
# needs a new id). So pushing a job file to main = queueing it on the box, no relay needed.
# Stop with: touch /tmp/stop_q15
cd /kaggle/working/SmartAgentATPG
Q=/kaggle/working/q15; L=/kaggle/working/logs15
mkdir -p $Q
while [ ! -f /tmp/stop_q15 ]; do
  if git fetch -q origin main 2>>$L/feeder.txt; then
    # fast-forward when possible (keeps HEAD = the code that runs, which records cite);
    # otherwise code only, unstaged again so no later commit picks it up by accident
    if ! git merge -q --ff-only origin/main 2>>$L/feeder.txt; then
      echo "$(date -u +%FT%T) ff failed, code-only checkout" >> $L/feeder.txt
      git checkout -q origin/main -- prototype/scripts prototype/src prototype/tests prototype/box 2>>$L/feeder.txt
      git reset -q 2>>$L/feeder.txt
    fi
    for f in $(git ls-tree --name-only origin/main prototype/box/jobs15/ 2>/dev/null); do
      id=$(basename $f)
      [ -f $Q/$id ] && continue
      git show origin/main:$f > $Q/$id.tmp && mv $Q/$id.tmp $Q/$id
      echo "$(date -u +%FT%T) fed $id" >> $L/feeder.txt
    done
  fi
  sleep 60
done

#!/bin/bash
# Stage 9 job feeder (Kaggle box; box/feeder8.sh with q9, logs9, box/jobs9): every 60 s, fetch origin/main, check out the CODE paths
# only (scripts, src, tests, circuits/real8, box/jobs9; never box/*.sh, which running
# workers are reading, and never results/), and copy every box/jobs9/*.job that the queue
# has not seen into it. Jobs can then be queued by pushing to main, with no notebook relay.
# An existing job file is never overwritten.
#
#   setsid nohup bash box/feeder9.sh &
W=/kaggle/working
REPO=$W/SmartAgentATPG
Q=$W/q9
LOG=$W/logs9
while true; do
  [ -f $Q/STOP ] && exit 0
  cd $REPO
  if git fetch -q origin main 2>>$LOG/feeder_err.txt; then
    git checkout -q origin/main -- prototype/scripts prototype/src prototype/tests prototype/circuits/real8 prototype/box/jobs9 2>>$LOG/feeder_err.txt
    for j in prototype/box/jobs9/*.job; do
      b=$(basename $j)
      if [ ! -e $Q/$b ]; then
        cp $j $Q/$b
        echo "$(date -u +%FT%T) fed $b ($(git rev-parse --short origin/main))" >> $LOG/feeder.txt
      fi
    done
  fi
  sleep 60
done

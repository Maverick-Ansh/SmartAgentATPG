#!/bin/bash
# Stage 10 feeder: box/feeder9.sh reading box/jobs10
# only (scripts, src, tests, circuits/real8, box/jobs9; never box/*.sh, which running
# workers are reading, and never results/), and copy every box/jobs9b/*.job that the queue
# has not seen into it. Jobs can then be queued by pushing to main, with no notebook relay.
# An existing job file is never overwritten.
#
#   setsid nohup bash box/feeder9.sh &
W=/kaggle/working
REPO=$W/SmartAgentATPG
Q=$W/q10
LOG=$W/logs10
while true; do
  [ -f $Q/STOP ] && exit 0
  cd $REPO
  if git fetch -q origin main 2>>$LOG/feeder_err.txt; then
    git checkout -q origin/main -- prototype/scripts prototype/src prototype/tests prototype/circuits/real8 prototype/box/jobs10 2>>$LOG/feeder_err.txt
    for j in prototype/box/jobs10/*.job; do
      b=$(basename $j)
      if [ ! -e $Q/$b ]; then
        cp $j $Q/$b
        echo "$(date -u +%FT%T) fed $b ($(git rev-parse --short origin/main))" >> $LOG/feeder.txt
      fi
    done
  fi
  sleep 60
done

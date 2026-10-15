#!/bin/bash
# Stage 7 results pusher (Kaggle box): every 10 minutes, and whenever a job
# finishes, copy results/stage7/, the Stage 7 checkpoints and the job logs onto
# a fresh commit on top of origin/main and force-push it to the throwaway
# branch kaggle-xfer. The laptop merges each payload into main as it lands, so
# the branch is never the only copy for long.
#
#   setsid nohup bash box/pusher.sh &
W=/kaggle/working
REPO=$W/SmartAgentATPG
X=$W/xfer
LOG=$W/logs7
cd $REPO
[ -d $X ] || git worktree add -f --detach $X origin/main >/dev/null 2>&1
last=""
while true; do
  [ -f $W/q/STOP_PUSH ] && exit 0
  now=$(ls $W/q/*.done 2>/dev/null | wc -l)
  (
    cd $X || exit 1
    git fetch -q origin main && git checkout -q --detach -f origin/main && git clean -qfd prototype/results/stage7 2>/dev/null
    mkdir -p prototype/results/stage7/logs prototype/results/stage7/ckpt
    rsync -a --exclude 'ckpt/' $REPO/prototype/results/stage7/ prototype/results/stage7/ 2>/dev/null
    rsync -a $REPO/prototype/build/stage7/ckpt/ prototype/results/stage7/ckpt/ 2>/dev/null
    rsync -a --include '*.txt' --include '*.job' --include '*.done' --exclude '*' $LOG/ prototype/results/stage7/logs/ 2>/dev/null
    cp $W/q/*.job $W/q/*.done prototype/results/stage7/logs/ 2>/dev/null
    date -u +%FT%T > prototype/results/stage7/logs/pushed_at.txt
    git add -f prototype/results/stage7 >/dev/null 2>&1
    git commit -qm "kaggle-xfer stage7 $(date -u +%FT%T)" >/dev/null 2>&1
    if git push -qf origin HEAD:refs/heads/kaggle-xfer 2>>$LOG/pusher_err.txt; then
      echo "$(date -u +%FT%T) pushed" >> $LOG/pusher.txt
    fi
  )
  for i in $(seq 60); do
    sleep 10
    n=$(ls $W/q/*.done 2>/dev/null | wc -l)
    [ "$n" != "$now" ] && break
  done
done

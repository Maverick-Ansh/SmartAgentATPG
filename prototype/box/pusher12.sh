#!/bin/bash
# Stage 12 results pusher (Kaggle box): every 10 minutes, and whenever a job finishes,
# copy results/stage12/, the Stage 12 checkpoints and the job logs onto a fresh commit on
# top of origin/main and force-push it to the throwaway branch kaggle-xfer. The laptop
# merges each payload into main as it lands.
#
#   setsid nohup bash box/pusher11.sh &
W=/kaggle/working
REPO=$W/SmartAgentATPG
X=$W/xfer12
Q=$W/q12
LOG=$W/logs12
cd $REPO
[ -d $X ] || git worktree add -f --detach $X origin/main >/dev/null 2>&1
while true; do
  [ -f $Q/STOP_PUSH ] && exit 0
  now=$(ls $Q/*.done 2>/dev/null | wc -l)
  (
    cd $X || exit 1
    git fetch -q origin main && git checkout -q --detach -f origin/main && git clean -qfd prototype/results/stage12 2>/dev/null
    mkdir -p prototype/results/stage12/logs prototype/results/stage12/ckpt
    rsync -a --exclude 'ckpt/' --exclude 'logs/' --exclude 'protocol.md' $REPO/prototype/results/stage12/ prototype/results/stage12/ 2>/dev/null
    rsync -a $REPO/prototype/build/stage12/ckpt/ prototype/results/stage12/ckpt/ 2>/dev/null
    rsync -a --include '*.txt' --include '*.json' --exclude '*' $LOG/ prototype/results/stage12/logs/ 2>/dev/null
    cp $Q/*.job $Q/*.done prototype/results/stage12/logs/ 2>/dev/null
    date -u +%FT%T > prototype/results/stage12/logs/pushed_at.txt
    git add -f prototype/results/stage12 >/dev/null 2>&1
    git commit -qm "kaggle-xfer stage12 $(date -u +%FT%T)" >/dev/null 2>&1
    if git push -qf origin HEAD:refs/heads/kaggle-xfer 2>>$LOG/pusher_err.txt; then
      echo "$(date -u +%FT%T) pushed" >> $LOG/pusher.txt
    fi
  )
  for i in $(seq 60); do
    sleep 10
    n=$(ls $Q/*.done 2>/dev/null | wc -l)
    [ "$n" != "$now" ] && break
  done
done

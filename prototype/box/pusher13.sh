#!/bin/bash
# Every 10 min: copy results/stage13 + logs into a throwaway worktree and force-push it to
# branch kaggle-xfer (so a dead box loses at most 10 minutes). Stop with: touch /tmp/stop_pusher13
cd /kaggle/working/SmartAgentATPG
rm -rf /kaggle/working/xfer13
git worktree add -f --detach /kaggle/working/xfer13 HEAD >/dev/null 2>&1
while [ ! -f /tmp/stop_pusher13 ]; do
  rsync -a --delete prototype/results/stage13/ /kaggle/working/xfer13/prototype/results/stage13/
  mkdir -p /kaggle/working/xfer13/prototype/results/stage13/logs
  cp /kaggle/working/logs13/*.log /kaggle/working/logs13/*.txt /kaggle/working/xfer13/prototype/results/stage13/logs/ 2>/dev/null
  (cd /kaggle/working/xfer13 && date -u +%FT%T > prototype/results/stage13/pushed_at.txt && \
   git add -f prototype/results/stage13 && git commit -qm "kaggle-xfer stage13 $(date -u +%FT%T)" && \
   git push -qf origin HEAD:refs/heads/kaggle-xfer) >> /kaggle/working/logs13/pusher.txt 2>&1
  for i in $(seq 60); do [ -f /tmp/stop_pusher13 ] && break; sleep 10; done
done

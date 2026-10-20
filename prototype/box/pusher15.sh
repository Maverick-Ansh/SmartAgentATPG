#!/bin/bash
# Every 10 min: copy results/stage15_18 + logs into a throwaway worktree and force-push it to
# branch kaggle-xfer. Stop with: touch /tmp/stop_pusher15
cd /kaggle/working/SmartAgentATPG
rm -rf /kaggle/working/xfer15
git worktree prune
git worktree add -f --detach /kaggle/working/xfer15 HEAD >/dev/null 2>&1
while [ ! -f /tmp/stop_pusher15 ]; do
  rsync -a --delete prototype/results/stage15_18/ /kaggle/working/xfer15/prototype/results/stage15_18/
  mkdir -p /kaggle/working/xfer15/prototype/results/stage15_18/logs
  cp /kaggle/working/logs15/*.log /kaggle/working/logs15/*.txt /kaggle/working/xfer15/prototype/results/stage15_18/logs/ 2>/dev/null
  (cd /kaggle/working/xfer15 && date -u +%FT%T > prototype/results/stage15_18/pushed_at.txt && \
   git add -f prototype/results/stage15_18 && git commit -qm "kaggle-xfer stage15_18 $(date -u +%FT%T)" && \
   git push -qf origin HEAD:refs/heads/kaggle-xfer) >> /kaggle/working/logs15/pusher.txt 2>&1
  for i in $(seq 60); do [ -f /tmp/stop_pusher15 ] && break; sleep 10; done
done

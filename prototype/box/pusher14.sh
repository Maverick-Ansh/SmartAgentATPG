#!/bin/bash
# Every 10 min: copy results/stage14 + logs into a throwaway worktree and force-push it to
# branch kaggle-xfer. Stop with: touch /tmp/stop_pusher14
cd /kaggle/working/SmartAgentATPG
rm -rf /kaggle/working/xfer14
git worktree prune
git worktree add -f --detach /kaggle/working/xfer14 HEAD >/dev/null 2>&1
while [ ! -f /tmp/stop_pusher14 ]; do
  rsync -a --delete prototype/results/stage14/ /kaggle/working/xfer14/prototype/results/stage14/
  mkdir -p /kaggle/working/xfer14/prototype/results/stage14/logs
  cp /kaggle/working/logs14/*.log /kaggle/working/logs14/*.txt /kaggle/working/xfer14/prototype/results/stage14/logs/ 2>/dev/null
  (cd /kaggle/working/xfer14 && date -u +%FT%T > prototype/results/stage14/pushed_at.txt && \
   git add -f prototype/results/stage14 && git commit -qm "kaggle-xfer stage14 $(date -u +%FT%T)" && \
   git push -qf origin HEAD:refs/heads/kaggle-xfer) >> /kaggle/working/logs14/pusher.txt 2>&1
  for i in $(seq 60); do [ -f /tmp/stop_pusher14 ] && break; sleep 10; done
done

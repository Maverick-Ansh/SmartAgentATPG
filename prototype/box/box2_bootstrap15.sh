#!/bin/bash
# Box 2 (box 1's Kaggle session was recycled ~18:00 UTC 2026-10-20, last pusher payload 17:52): mark every
# job box 1 finished with rc 0 as done, so the queue resumes where box 1 stopped. Their outputs were
# committed to main from box 1's last payload (results/stage15_18/, logs in logs_box1/).
Q=/kaggle/working/q15; L=/kaggle/working/logs15
mkdir -p $Q $L
cd /kaggle/working/SmartAgentATPG/prototype
for id in $(cat results/stage15_18/logs_box1/done_box1.txt); do
  mkdir -p $Q/$id.claim; echo 0 > $Q/$id.done
done
echo "$(date -u +%FT%T) box2 marked $(wc -l < results/stage15_18/logs_box1/done_box1.txt) box-1 jobs done" >> $L/worker.txt

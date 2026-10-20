#!/bin/bash
# every 2 min: load, memory, GPU, process counts -> logs15/mon.txt (pushed)
while [ ! -f /tmp/stop_pusher15 ]; do
  echo "$(date -u +%FT%T) load=$(cut -d' ' -f1-3 /proc/loadavg) mem_avail_mb=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) \
gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ') \
bench=$(pgrep -fc '[s]tage15_bench') adapt=$(pgrep -fc '[s]tage15_adapt') screen=$(pgrep -fc '[s]tage15_screen')" \
    >> /kaggle/working/logs15/mon.txt
  sleep 120
done

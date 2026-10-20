#!/bin/bash
# every 2 min: load, memory, GPU, bench/adapt process count -> logs14/mon.txt (pushed)
while [ ! -f /tmp/stop_pusher14 ]; do
  echo "$(date -u +%FT%T) load=$(cut -d' ' -f1-3 /proc/loadavg) mem_avail_mb=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) \
gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ') \
bench=$(pgrep -fc '[s]tage14_bench') adapt=$(pgrep -fc '[s]tage14_adapt')" >> /kaggle/working/logs14/mon.txt
  sleep 120
done

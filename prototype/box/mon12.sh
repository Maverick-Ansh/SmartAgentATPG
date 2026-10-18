#!/bin/bash
# Stage 12 box monitor: memory, load and GPU every 2 minutes into logs12/mon.txt
while true; do
  echo "$(date -u +%FT%T) $(cut -d' ' -f1-3 /proc/loadavg) mem_avail_MB=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) gpu=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';')" >> /kaggle/working/logs12/mon.txt
  sleep 120
done

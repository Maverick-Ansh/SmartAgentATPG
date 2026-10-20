#!/bin/bash
# Stage 13 main benchmark on a Kaggle box (4 vCPU): 4 single-thread processes at a time,
# every method on every fault, CPU inference.
#   bash box/stage13_jobs.sh <tag> [extra stage13_bench.py args]
# A job line is "<circuit> <shard>"; one log per job; failures -> <tag>_fail.txt.
TAG=${1:-main}
shift
export EXTRA="$*" TAG
cd /kaggle/working/SmartAgentATPG/prototype
mkdir -p /kaggle/working/logs13
export PATH=/root/oss-cad-suite/bin:$PATH
JOBLIST=${JOBLIST:-"c1355 0/3
c1355 1/3
c1355 2/3
c1908 0/3
c1908 1/3
c1908 2/3
c6288 0/2
c6288 1/2
c7552 0/2
c7552 1/2
c432 0/1"}
one() {
  local c=$1 s=$2
  local log=/kaggle/working/logs13/${TAG}_${c}_${s/\//of}.log
  python scripts/stage13_bench.py --circuit "$c" --shard "$s" --tag "$TAG" $EXTRA > "$log" 2>&1 \
    || echo "FAIL $c $s" >> /kaggle/working/logs13/${TAG}_fail.txt
}
export -f one
echo "$JOBLIST" | xargs -P 4 -L 1 bash -c 'one "$0" "$1"'
echo "JOBS13_DONE $TAG $(date -u +%FT%T)" >> /kaggle/working/logs13/${TAG}_done.txt

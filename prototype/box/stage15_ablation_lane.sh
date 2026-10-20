#!/bin/bash
# Stage 15 ablation, one GPU lane: bash box/stage15_ablation_lane.sh <gpu> "<circuit> ..."
# techmap, strict, seed 0. abl_L300on = Stage 14's recipe exactly (must reproduce its checkpoint
# md5) and runs first on each circuit, so it pays the one-time legacy cube rebuild; the fast
# configs then read cubes from the cache, as a screen that keeps its cubes would give them.
GPU=$1; LIST=$2
cd /kaggle/working/SmartAgentATPG/prototype
export PATH=/root/oss-cad-suite/bin:$PATH PYTHONHASHSEED=0
L=/kaggle/working/logs15
run() {
  local tag=$1 c=$2; shift 2
  python scripts/stage15_adapt.py --circuit $c --flow techmap --strict --seed 0 --device cuda:$GPU --tag $tag "$@" \
    > $L/abl_${tag}_$c.log 2>&1 || echo "FAIL $tag $c" >> $L/abl_fail.txt
}
for c in $LIST; do
  run abl_L300on $c --steps 300 --det on --max-val 400 --eval-at 0,50,100,150,200,250,300 --compute-gate
  run abl_F300on $c --steps 300 --det on
  run abl_F300off $c --steps 300 --det off
  run abl_F100on $c --steps 100 --det on
  run abl_F100off $c --steps 100 --det off
  run abl_F50off $c --steps 50 --det off
  run abl_F25off $c --steps 25 --det off
done
echo "ABL15_LANE_DONE $GPU $(date -u +%FT%T)" >> $L/abl_done.txt

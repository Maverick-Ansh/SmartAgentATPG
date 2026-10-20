#!/bin/bash
# One GPU lane of per-circuit adaptation: bash box/stage14_adapt_lane.sh <gpu> "<c>:<src> ..." [extra args]
# Each success touches results/stage14/ckpt/<c>[_strict][_<flow>].pt.done, which the bench jobs wait on.
GPU=$1; LIST=$2; shift 2
cd /kaggle/working/SmartAgentATPG/prototype
export PATH=/root/oss-cad-suite/bin:$PATH
SFX=""; [[ " $* " == *" --strict "* ]] && SFX="_strict"
FLOW=$(echo " $* " | sed -n 's/.* --flow \([^ ]*\) .*/\1/p')
[ -n "$FLOW" ] && [ "$FLOW" != techmap ] && SFX="${SFX}_$FLOW"
for cs in $LIST; do
  c=${cs%%:*}; src=${cs##*:}
  python scripts/stage14_adapt.py --circuit $c --source $src --device cuda:$GPU "$@" \
    > /kaggle/working/logs14/adapt_${c}${SFX}.log 2>&1 \
    && touch results/stage14/ckpt/${c}${SFX}.pt.done \
    || echo "FAIL adapt $c$SFX" >> /kaggle/working/logs14/adapt_fail.txt
done
echo "LANE14_DONE $GPU $SFX $(date -u +%FT%T)" >> /kaggle/working/logs14/adapt_done.txt

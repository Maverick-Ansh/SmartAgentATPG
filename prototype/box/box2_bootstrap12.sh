#!/bin/bash
# Stage 12, second box: resume after box 1 stopped (~21:24 UTC 2026-10-18: notebook relay stalled ~20:58, last
# pusher payload 21:23:35; its main runs were at iterations 150-190 of 240).
# Jobs whose outputs box 1 already committed to main are marked done: their records are in results/stage12/
# (census.json, repro/, r8_{techmap,gates}/ for Z, runs/*_pil*.json, audit.json). So this box runs only the
# builds, the tests, the 12 registered main runs (deterministic: they must reproduce box 1's iteration-80 / 160
# snapshot hashes, kept in results/stage12/ckpt_box1/) and the evaluation chain.
W=/kaggle/working; Q=$W/q12; LOG=$W/logs12
mkdir -p $Q $LOG
cd $W/SmartAgentATPG/prototype
for id in 10_census 10b_census 12_repro_stage11 13_r8_Z_techmap 13_r8_Z_gates 15_pilot_uni 15_pilot_heur \
          15_pilot_heur_nosafe 15_pilot_adv1e-2 15_pilot_adv3e-3 15_pilot_adv1e-2_nosafe 15_pilot_adv1e-2_rep 16_audit; do
  cp box/jobs12/$id.job $Q/
  mkdir -p $Q/$id.claim
  echo 0 > $Q/$id.done
  echo "$(date -u +%FT%T) box2 marked $id done (box 1's committed record)" >> $LOG/worker.txt
done
echo BOX2_BOOTSTRAP_DONE

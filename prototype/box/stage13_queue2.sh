#!/bin/bash
# Stage 13 second queue (after box/stage13_queue.sh): clean single-pass runtimes on the dev
# circuits, a second checkpoint, and tau sensitivity on the dev hard faults.
L=/kaggle/working/logs13
cd /kaggle/working/SmartAgentATPG/prototype
export PATH=/root/oss-cad-suite/bin:$PATH
for i in $(seq 1080); do grep -q QUEUE13_DONE $L/queue.txt 2>/dev/null && break; sleep 10; done
grep -q QUEUE13_DONE $L/queue.txt || { echo "queue1 never finished" >> $L/queue2.txt; exit 1; }
git pull -q --autostash >> $L/queue2.txt 2>&1
git log --oneline -1 >> $L/queue2.txt
echo "queue2 start $(date -u +%FT%T)" >> $L/queue2.txt

# dev3: every runtime-relevant method in ONE pass (fixed Sb accounting), dev circuits
bash box/stage13_jobs.sh dev3 --methods M0 M1 R R1 SC M2b M3b S Sb

# the M0-hard dev faults + all of c7552 (the unseen circuit with regressions)
HARD="c1355 0/2
c1355 1/2
c1908 0/1
c432 0/1
c6288 0/1"
SL=results/stage8/ckpt/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt
JOBLIST="$HARD" bash box/stage13_jobs.sh ckSL_hard --ckpt $SL --methods M2 M2b M3b Sb --only-idx-dir build/stage13
JOBLIST="c7552 0/2
c7552 1/2" bash box/stage13_jobs.sh ckSL_c7552 --ckpt $SL --methods M0 M2 M2b M3b Sb
for T in 0.0 0.25; do
  JOBLIST="$HARD
c7552 0/1" bash box/stage13_jobs.sh tau${T}_hard --tau $T --methods M2 M2b M3b Sb --only-idx-dir build/stage13
done
echo "QUEUE13B_DONE $(date -u +%FT%T)" >> $L/queue2.txt

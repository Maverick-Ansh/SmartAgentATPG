#!/bin/bash
# Stage 13 third queue (protocol addendum A): every fault of the unseen circuits, screened
# by M0@10; M0@200 / S / Sb / SC on the faults the screen leaves unresolved.
L=/kaggle/working/logs13
cd /kaggle/working/SmartAgentATPG/prototype
export PATH=/root/oss-cad-suite/bin:$PATH
for i in $(seq 1440); do grep -q QUEUE13B_DONE $L/queue2.txt 2>/dev/null && break; sleep 10; done
grep -q QUEUE13B_DONE $L/queue2.txt || { echo "queue2 never finished" >> $L/queue3.txt; exit 1; }
git pull -q --autostash >> $L/queue3.txt 2>&1
git log --oneline -1 >> $L/queue3.txt
echo "queue3 start $(date -u +%FT%T)" >> $L/queue3.txt
U="--all-faults --escalated-only --methods M0 S Sb SC"
JOBLIST="c6288 0/4
c6288 1/4
c6288 2/4
c6288 3/4
c7552 0/3
c7552 1/3
c7552 2/3
c5315 0/2
c5315 1/2
c3540 0/2
c3540 1/2
c2670 0/1" bash box/stage13_jobs.sh u_iscas $U
JOBLIST="r8_b14 0/4
r8_b14 1/4
r8_b14 2/4
r8_b14 3/4
r8_s15850 0/2
r8_s15850 1/2
r8_s13207 0/2
r8_s13207 1/2
r8_s9234 0/1
r8_s5378 0/1
r8_b12 0/1
r8_b11 0/1
r8_b04 0/1
r8_b07 0/1
r8_s1423 0/1
r8_s1488 0/1
r8_s1196 0/1
r8_s953 0/1
r8_s820 0/1
r8_s641 0/1
r8_s526 0/1
r8_s510 0/1
r8_s386 0/1" bash box/stage13_jobs.sh u_r8 --source r8 $U
echo "QUEUE13C_DONE $(date -u +%FT%T)" >> $L/queue3.txt

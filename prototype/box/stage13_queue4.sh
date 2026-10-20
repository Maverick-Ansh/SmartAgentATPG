#!/bin/bash
# Stage 13 fourth queue (exploratory, nothing registered): random patterns first (RSb) vs the
# fastest classical flow (R1), one pass per circuit with M0 and Sb as runtime anchors; then
# the suite tests that needed the held-out builds, and the Stage 13 tests again.
L=/kaggle/working/logs13
cd /kaggle/working/SmartAgentATPG/prototype
export PATH=/root/oss-cad-suite/bin:$PATH
for i in $(seq 1440); do grep -q QUEUE13C_DONE $L/queue3.txt 2>/dev/null && break; sleep 10; done
grep -q QUEUE13C_DONE $L/queue3.txt || { echo "queue3 never finished" >> $L/queue4.txt; exit 1; }
git pull -q --autostash >> $L/queue4.txt 2>&1
git log --oneline -1 >> $L/queue4.txt
echo "queue4 start $(date -u +%FT%T)" >> $L/queue4.txt
JOBLIST="c1355 0/2
c1355 1/2
c1908 0/2
c1908 1/2
c432 0/1
c6288 0/1
c7552 0/1
c880 0/1
c499 0/1
c2670 0/1
c3540 0/1
c5315 0/1" bash box/stage13_jobs.sh x_rsb --methods M0 R1 Sb RSb
python -m pytest -q -p no:cacheprovider tests/test_hybrid_podem.py \
  "tests/test_ppo_atpg.py::test_model_f_reproduces_its_stage45_detection_bits" \
  tests/test_stage45_followups.py tests/test_stage65.py > $L/suite_rerun.log 2>&1
echo "SUITE_RERUN_RC $?" >> $L/suite_rerun.log
echo "QUEUE13D_DONE $(date -u +%FT%T)" >> $L/queue4.txt

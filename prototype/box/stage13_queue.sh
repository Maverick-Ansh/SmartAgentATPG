#!/bin/bash
# Stage 13 follow-up queue: waits for the main pass (done-file), then dev2, the frozen
# confirmation run, and the 2000-backtrack sweep on the dev hard faults. One stage at a time,
# 4 processes each (box/stage13_jobs.sh).
L=/kaggle/working/logs13
cd /kaggle/working/SmartAgentATPG/prototype
export PATH=/root/oss-cad-suite/bin:$PATH
for i in $(seq 720); do [ -f $L/main_done.txt ] && break; sleep 10; done
[ -f $L/main_done.txt ] || { echo "main never finished" >> $L/queue.txt; exit 1; }
git pull -q --autostash >> $L/queue.txt 2>&1
git log --oneline -1 >> $L/queue.txt
echo "queue start $(date -u +%FT%T)" >> $L/queue.txt

# dev2: post-hoc variants on the dev circuits
bash box/stage13_jobs.sh dev2 --methods M2t M3b Sb R1 SC

# confirmation circuits: build the held-out fault lists (same command as Stage 4)
python scripts/stage4_build.py --jobs 3 --circuits c2670 c3540 c5315 >> $L/queue.txt 2>&1 || exit 1
JOBLIST="c880 0/2
c880 1/2
c499 0/1
c2670 0/1
c3540 0/1
c5315 0/1" bash box/stage13_jobs.sh conf --methods M0 M1 R1 SC M2 M2b M2t M2r M3 M3b S Sb

# 10x budget on the dev faults M0 aborted at 200
python - <<'EOF' >> $L/queue.txt 2>&1
import glob, json, collections
hard = collections.defaultdict(set)
for fn in glob.glob("results/stage13/runs/main/*.jsonl"):
    for line in open(fn):
        r = json.loads(line)
        if r["kind"] == "fault" and r["method"] == "M0" and r["status"] == "ABORTED":
            hard[r["circuit"]].add(r["idx"])
import os
os.makedirs("build/stage13", exist_ok=True)
for c, s in hard.items():
    open(f"build/stage13/hard_{c}.txt", "w").write("\n".join(map(str, sorted(s))))
    print("hard", c, len(s))
EOF
JL=""
for c in c1355 c1908 c7552 c432 c6288; do
  [ -s build/stage13/hard_$c.txt ] || continue
  if [ $c = c1355 ]; then JL="$JL
$c 0/3
$c 1/3
$c 2/3"; else JL="$JL
$c 0/1"; fi
done
JOBLIST="$(echo "$JL" | sed '/^$/d')" bash box/stage13_jobs.sh b2000 --limit 2000 --timeout 120 \
  --methods M0 M1 M2b Sb SC --only-idx-dir build/stage13
echo "QUEUE13_DONE $(date -u +%FT%T)" >> $L/queue.txt

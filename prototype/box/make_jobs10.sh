#!/bin/bash
# Stage 10: write the main-comparison job files into box/jobs10 (run on the laptop, then push).
#
#   bash box/make_jobs10.sh N SNAPS DET      e.g.  bash box/make_jobs10.sh 240 80,160,240 on
#
# 20_*: the 8 training runs (PPO and SL, seeds 0-3; seeds 0-1 sort first so a pair runs together)
# 21_*: R8 (validation) for every snapshot, 4 shards; 22: selection.json
# 23_* / 24_*: test and gates-flow scoring of the selected ids (+ final iterates and the start)
# 25: report; 26: full test suite
N=$1; SNAPS=$2; DET=$3
D=$( [ "$DET" = on ] && echo _det || echo "" )
J=box/jobs10
RUNS=""
for s in 0 1 2 3; do
  for arm in ppo sl; do
    id=20_s${s}_${arm}
    RUNS="$RUNS $id"
    cat > $J/$id.job <<EOF
set -x
# needs: 01_flow_gates 02b_build_r8
PYTHONHASHSEED=0 python scripts/stage10_ppo.py --arm $arm --seed $s --iters $N --snapshots $SNAPS --eval-every $((N / 6)) --det $DET || exit 1
EOF
  done
done
ONLY="^s10/(ppo|sl)${D}_${N}_s[0-3]_at"
k=0
for rep in techmap gates; do
  for sh in 0 1; do
    cat > $J/21_r8_${rep}_$sh.job <<EOF
set -x
# needs:$RUNS
STAGE7_VERIFY=0 python scripts/stage10_eval.py --mode r8 --rep $rep --only '$ONLY' --shard $sh/2 || exit 1
EOF
  done
done
cat > $J/22_select.job <<EOF
set -x
# needs: 21_r8_techmap_0 21_r8_techmap_1 21_r8_gates_0 21_r8_gates_1
python scripts/stage10_select.py --iters $N $( [ "$DET" = on ] && echo --det ) || exit 1
EOF
SEL='$(python -c "import json; s=json.load(open(\"results/stage10/selection.json\")); ids=s[\"test_ids\"]+s[\"secondary_ids\"]; print(\"^(\"+\"|\".join(i.replace(\".\",\"[.]\") for i in ids)+\"|s8/independent_care_sur0[.]1_1c_5000_s2_enc-topo_data-gatesmix)\$\")")'
for sh in 0 1; do
  cat > $J/23_test_$sh.job <<EOF
set -x
# needs: 22_select
ONLY="$SEL"
STAGE7_VERIFY=1 python scripts/stage10_eval.py --mode test --only "\$ONLY" --shard $sh/2 || exit 1
EOF
  cat > $J/24_flows_$sh.job <<EOF
set -x
# needs: 22_select
ONLY="$SEL"
STAGE7_VERIFY=0 python scripts/stage10_eval.py --mode flows --sets '^gates:test-circuit:' --only "\$ONLY" --shard $sh/2 || exit 1
EOF
done
cat > $J/25_report.job <<EOF
set -x
# needs: 23_test_0 23_test_1 24_flows_0 24_flows_1 14_audit_summary
python scripts/stage10_report.py || exit 1
EOF
cat > $J/26_tests_full.job <<EOF
set -x
# needs: 22_select
python -m pytest -q tests/ 2>&1 | tail -15
EOF
ls $J | grep '^2'

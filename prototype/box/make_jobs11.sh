#!/bin/bash
# Stage 11: write the main-comparison job files into box/jobs11 (run on the laptop, then push).
#
#   bash box/make_jobs11.sh N SNAPS "SEEDS"      e.g.  bash box/make_jobs11.sh 200 70,140,200 "0 1 2 3"
#
# 20_*: the training runs (arms ppo / adv / heur x seeds, determinism on; a seed's three arms sort
#       together so a seed's runs share the box at the same time)
# 21_*: R8 (validation) for every snapshot, 4 shards; 22: selection.json
# 23_* / 24_*: test and gates-flow scoring of the selected ids, the final iterates and arm A
# 25: report; 26: full test suite
N=$1; SNAPS=$2; SEEDS=${3:-"0 1 2 3"}
J=box/jobs11
RUNS=""
for s in $SEEDS; do
  for arm in ppo adv heur; do
    id=20_s${s}_${arm}
    RUNS="$RUNS $id"
    cat > $J/$id.job <<EOF
set -x
# needs: 16_audit
PYTHONHASHSEED=0 python scripts/stage11_marl.py --arm $arm --seed $s --iters $N --snapshots $SNAPS --eval-every $((N / 5)) --det on || exit 1
EOF
  done
done
ONLY="^s11/(ppo|adv|heur)_det_${N}_s[0-9]+_at"
for rep in techmap gates; do
  for sh in 0 1; do
    cat > $J/21_r8_${rep}_$sh.job <<EOF
set -x
# needs:$RUNS
STAGE7_VERIFY=0 python scripts/stage11_eval.py --mode r8 --rep $rep --only '$ONLY' --shard $sh/2 || exit 1
EOF
  done
done
cat > $J/22_select.job <<EOF
set -x
# needs: 21_r8_techmap_0 21_r8_techmap_1 21_r8_gates_0 21_r8_gates_1
python scripts/stage11_select.py --iters $N --seeds $SEEDS --det || exit 1
EOF
SEL='$(python -c "import json; s=json.load(open(\"results/stage11/selection.json\")); ids=s[\"test_ids\"]+s[\"secondary_ids\"]; print(\"^(\"+\"|\".join(i.replace(\".\",\"[.]\") for i in ids)+\"|s10/ppo_det_240_s0_at160)\$\")")'
for sh in 0 1; do
  cat > $J/23_test_$sh.job <<EOF
set -x
# needs: 22_select
ONLY="$SEL"
STAGE7_VERIFY=1 python scripts/stage11_eval.py --mode test --only "\$ONLY" --shard $sh/2 || exit 1
EOF
  cat > $J/24_flows_$sh.job <<EOF
set -x
# needs: 22_select
ONLY="$SEL"
STAGE7_VERIFY=0 python scripts/stage11_eval.py --mode flows --sets '^gates:test-circuit:' --only "\$ONLY" --shard $sh/2 || exit 1
EOF
done
cat > $J/25a_latency.job <<EOF
set -x
# needs: 23_test_0 23_test_1 24_flows_0 24_flows_1
python scripts/stage6_latency.py --run A=results/stage10/ckpt/ppo_det_240_s0_at160.pt C=build/stage11/ckpt/adv_det_${N}_s0_at${N}.pt --out results/stage11/latency.json || exit 1
EOF
cat > $J/25_report.job <<EOF
set -x
# needs: 23_test_0 23_test_1 24_flows_0 24_flows_1 25a_latency
python scripts/stage11_report.py || exit 1
EOF
cat > $J/26_tests_full.job <<EOF
set -x
# needs: 22_select
python -m pytest -q tests/ 2>&1 | tail -15
EOF
ls $J | grep '^2'

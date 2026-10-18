#!/bin/bash
# Stage 12: write the main-comparison job files into box/jobs12 (run on the laptop, then push).
#
#   bash box/make_jobs12.sh N SNAPS "SEEDS" ADV_LR SAFE     e.g.  bash box/make_jobs12.sh 240 80,160,240 "0 1 2 3" 3e-3 1
#
# 20_*: the training runs (arms uni / heur / adv x seeds, determinism on; a seed's three arms sort together)
# 21_*: R8 (validation) for every snapshot, 4 shards per flow; 22: selection.json
# 23_* / 24_*: test and gates-flow scoring of the selected ids, the final iterates and Z; 24v_*: V7 (analysis)
# 25: latency + report; 26: full test suite
N=$1; SNAPS=$2; SEEDS=${3:-"0 1 2 3"}; ADV_LR=${4:?adversary learning rate}; SAFE=${5:?safeguards 0/1}
J=box/jobs12
RUNS=""
for s in $SEEDS; do
  for arm in uni heur adv; do
    id=20_s${s}_${arm}
    X=""
    [ $arm != uni ] && X=" --safeguards $SAFE"
    [ $arm = adv ] && X="$X --adv-lr $ADV_LR"
    RUNS="$RUNS $id"
    cat > $J/$id.job <<EOF
set -x
# needs: 16_audit
PYTHONHASHSEED=0 python scripts/stage12_marl.py --arm $arm --seed $s --iters $N --snapshots $SNAPS --eval-every $((N / 5)) --det on$X || exit 1
EOF
  done
done
ONLY="^s12/(uni|heur|adv)_det_${N}_s[0-9]+_at"
SH=4
R8DEPS=""; TDEPS=""
for rep in techmap gates; do
  for sh in $(seq 0 $((SH - 1))); do
    R8DEPS="$R8DEPS 21_r8_${rep}_$sh"
    cat > $J/21_r8_${rep}_$sh.job <<EOF
set -x
# needs:$RUNS
STAGE7_VERIFY=0 python scripts/stage12_eval.py --mode r8 --rep $rep --only '$ONLY' --shard $sh/$SH || exit 1
EOF
  done
done
cat > $J/22_select.job <<EOF
set -x
# needs:$R8DEPS
python scripts/stage12_select.py --iters $N --seeds $SEEDS --det || exit 1
EOF
SEL='$(python -c "import json; s=json.load(open(\"results/stage12/selection.json\")); ids=s[\"test_ids\"]+s[\"secondary_ids\"]; print(\"^(\"+\"|\".join(i.replace(\".\",\"[.]\") for i in ids)+\"|s10/ppo_det_240_s0_at160)\$\")")'
SELV='$(python -c "import json; s=json.load(open(\"results/stage12/selection.json\")); ids=s[\"test_ids\"]; print(\"^(\"+\"|\".join(i.replace(\".\",\"[.]\") for i in ids)+\"|s10/ppo_det_240_s0_at160)\$\")")'
for sh in $(seq 0 $((SH - 1))); do
  TDEPS="$TDEPS 23_test_$sh 24_flows_$sh"
  cat > $J/23_test_$sh.job <<EOF
set -x
# needs: 22_select
ONLY="$SEL"
STAGE7_VERIFY=1 python scripts/stage12_eval.py --mode test --only "\$ONLY" --shard $sh/$SH || exit 1
EOF
  cat > $J/24_flows_$sh.job <<EOF
set -x
# needs: 22_select
ONLY="$SEL"
STAGE7_VERIFY=0 python scripts/stage12_eval.py --mode flows --sets '^gates:test-circuit:' --only "\$ONLY" --shard $sh/$SH || exit 1
EOF
done
for rep in techmap gates; do
  for sh in 0 1; do
    TDEPS="$TDEPS 24v_v7_${rep}_$sh"
    cat > $J/24v_v7_${rep}_$sh.job <<EOF
set -x
# needs: 22_select
ONLY="$SELV"
STAGE7_VERIFY=0 python scripts/stage12_eval.py --mode v7 --rep $rep --only "\$ONLY" --shard $sh/2 || exit 1
EOF
  done
done
cat > $J/25a_latency.job <<EOF
set -x
# needs:$TDEPS
python scripts/stage6_latency.py --run Z=results/stage10/ckpt/ppo_det_240_s0_at160.pt C=build/stage12/ckpt/adv_det_${N}_s0_at${N}.pt --out results/stage12/latency.json || exit 1
EOF
cat > $J/25_report.job <<EOF
set -x
# needs:$TDEPS 25a_latency
python scripts/stage12_report.py || exit 1
EOF
cat > $J/26_tests_full.job <<EOF
set -x
# needs: 22_select
python -m pytest -q tests/ 2>&1 | tail -15
EOF
ls $J | grep '^2'

#!/bin/bash
# Stage 7 box setup (Kaggle, 2 x T4): the exact commands the Stage 7 box ran.
# Needs a GitHub token in /root/.git-credentials (Kaggle secret GITHUB_TOKEN).
set -x
mkdir -p /kaggle/working/logs7
cd /kaggle/working
[ -d SmartAgentATPG ] || git clone -q https://github.com/Maverick-Ansh/SmartAgentATPG.git
pip install -q torch_geometric==2.8.1 pytest networkx 2>&1 | tail -3
if [ ! -x /root/oss-cad-suite/bin/yosys ]; then
  cd /root && curl -sSL -o ocs.tgz https://github.com/YosysHQ/oss-cad-suite-build/releases/download/2026-10-10/oss-cad-suite-linux-x64-20261010.tgz && tar xzf ocs.tgz && rm ocs.tgz
fi
/root/oss-cad-suite/bin/yosys -V && echo YOSYS_OK
export PATH=/root/oss-cad-suite/bin:$PATH
cd /kaggle/working/SmartAgentATPG/prototype
mkdir -p build/iscas85
python scripts/stage4_build.py --jobs 3 --circuits c17 c432 c499 c880 c1908 c2670 c3540 c5315 c7552 c6288 || exit 1
python scripts/stage4_build.py --jobs 1 --circuits c1355 --limit 200 || exit 1
python scripts/stage6_build.py --jobs 4 --faults 400 --limit 200 || exit 1
cp results/stage6/synth_build.json /kaggle/working/logs7/synth_build_box.json
git checkout -- results/stage6/synth_build.json
echo SETUP_DONE $(date -u +%FT%T)
# then: setsid nohup bash box/worker.sh <gpu> <name> [pattern] &  and  setsid nohup bash box/pusher.sh &

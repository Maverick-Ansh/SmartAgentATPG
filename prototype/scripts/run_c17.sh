#!/usr/bin/env bash
# Stage 01 end to end on c17, then the test suite. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/.."

# OSS CAD Suite on Windows needs its lib/ alongside bin/ on PATH.
if [ -d "$HOME/oss-cad-suite/bin" ]; then
  export PATH="$HOME/oss-cad-suite/bin:$HOME/oss-cad-suite/lib:$PATH"
fi

echo "### c17, structure-preserving flow, stem fault on the fanout net G11"
python -m src.inspect_graph --verilog circuits/c17.v --flow techmap \
       --fault G11:SA1 --exhaustive

# abc renames internal nets, so ask the graph what the branch is called rather
# than hard-coding a name that a different yosys version would spell otherwise.
BRANCH=$(python -c "
from src.graph_builder import circuit_from_verilog
g = circuit_from_verilog('circuits/c17.v', 'build/c17_nand.json', flow='nand')
s = g.id_of('G3')
print('G3->' + g.nodes[g.successors(s)[0]].name)
")

echo
echo "### c17 as the published 6-NAND netlist, branch fault ${BRANCH}"
python -m src.inspect_graph --verilog circuits/c17.v --flow nand \
       --fault "${BRANCH}:SA0" --exhaustive --max-edges 14

echo
echo "### tests"
python -m pytest tests -q

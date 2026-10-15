# MARL–HGAT prototype: REPRESENT and ENCODE

The circuit-to-embedding front end of **MARL–HGAT**, the architecture proposed
in `../paper/survey_full.tex`. Built so far:

| build plan | paper | question it answers | deliverable |
|---|---|---|---|
| Stages 1–2 | Stage 01 Represent | given a Verilog netlist and a stuck-at fault, what is the structured object an HGAT should consume? | `HeteroData(G, fault)` |
| Stage 3 | Stage 02 Encode | can a relation-aware attention encoder turn that object into node embeddings that carry the circuit and the fault? | `HGATEncoder(data) -> [N, d]` |
| Stage 3.5 | Stage 02 Encode | can it see far enough? One shared block run K times, measured out to K = 64 | `HGATEncoder(..., num_steps=K, shared_weights=True, input_injection=True)` |
| Stage 4 | first policy (supervised) | given (circuit, fault), can the Stage 3.5 embeddings directly emit a detecting PI vector? PODEM is the teacher, fault simulation the judge | `VectorPolicy(data) -> logits [num PIs]` |
| Stage 4.5 | better supervised policy | which cheap supervised change raises exact detection? (budget, multi-target, PI interaction, detection surrogate: model F) | `results/stage45/ckpt/` |
| Stage 5 | exact-reward fine-tuning | does a one-step PPO bandit on the exact simulator's verdict improve on model F? | `PPOPolicy`, `results/stage5/ckpt/` |
| Stage 6 | generalization | is transfer to unseen circuits limited by the data, the encoder or the PI head? (generated circuits, topological-order encoder; new baseline CA) | `TopoHGATEncoder`, `results/stage6/ckpt/` |

**This README documents Stages 1–2. The encoder has its own write-up in
[`HGAT.md`](HGAT.md)**: equations, design decisions, tests, the mutation check,
the ISCAS-85 sweep, the probe experiment, and (§7) the Stage 3.5 study of
reach, oversmoothing and the no-cone ablation.

**Stage 4.5 is in [`Stage4_5.md`](Stage4_5.md); Stage 5 (exact-reward PPO from model F)
is in [`Stage5.md`](Stage5.md); Stage 6 (generalization to unseen circuits) is in
[`Stage6.md`](Stage6.md); Stage 6.5 (validating the CA baseline) is in
[`Stage6_5.md`](Stage6_5.md); Stage 7 (a transfer-focused validation suite, the NAND /
NOR cell-vocabulary test, structural diversity against longer training) is in
[`Stage7.md`](Stage7.md).** Still no adversary, no multi-step environment, no
search or classical fallback at inference.

**Stage 4 (direct test-vector synthesis) is written up in [`Stage4.md`](Stage4.md).**
It is supervised only: PODEM makes the targets offline, the Stage 2 simulator
scores every generated vector. There is still no PPO, no adversary, no
Gumbel-Softmax, no reward. Those are later stages and they are deliberately absent. The bar is
correctness, not speed.

```
        circuits/c17.v                     Verilog
              |
              |  yosys_parser.synthesize()          proc, flatten, opt,
              v                                     techmap, [abc], splitnets
        build/c17_techmap.json             Yosys JSON netlist
              |
              |  yosys_parser.load_netlist()
              v
        Netlist                            cells, ports, netnames, bit ids
              |
              |  graph_builder.build_graph()
              v
        CircuitGraph                       PI / gate / PO / const nodes,
              |                            directed signal-flow DAG
              |  fault.Fault + fault.fault_cone()
              v
        (G, fault, FI(s), FO(s))           stuck-at site + cones
              |
              |  dataset.to_heterodata()
              v
        HeteroData                         x = [structural | fault]
          node.x                           DRIVE   src -> dst
          (node, drive,   node).edge_index JUSTIFY dst -> src
          (node, justify, node).edge_index
              |
              |  hgat.HGATEncoder()                 Stage 3, see HGAT.md:
              v                                     per-relation W_r, a_r,
        node embeddings [N, d]                      phi(t_i, t_j), residual
```

---

## Requirements

| Tool | Needed | Verified with |
|---|---|---|
| Yosys | synthesis | 0.68+120 (OSS CAD Suite) |
| Python | 3.9+ | 3.12.6 |
| PyTorch | tensors | 2.12.0+cpu |
| PyTorch Geometric | `HeteroData` | 2.8.0 |
| numpy, networkx | graphs, test oracle | 2.x, 3.6.1 |
| pytest | tests | 9.1.1 |

```bash
pip install torch torch_geometric numpy networkx pytest
# yosys: conda install -c conda-forge yosys
#        or https://github.com/YosysHQ/oss-cad-suite-build/releases
```

Yosys is found automatically on `PATH`, at `~/oss-cad-suite/bin/`, or via the
`YOSYS` environment variable. On Windows the OSS CAD Suite binary needs its
sibling `lib/` directory on `PATH` too, or it exits `0xC0000135` with no
message; `yosys_parser` handles that for you.

---

## Run it

```bash
cd prototype

# the fault-conditioned graph, printed: nodes, DRIVE, JUSTIFY, fault, cones,
# HeteroData. Default: canonical 6-NAND c17 with G16 stuck-at-0.
python inspect_graph.py
python inspect_graph.py --fault "G11->G16:SA1"              # a branch fault
python inspect_graph.py --json build/c17_techmap.json --fault G19:SA0  # any Yosys JSON

# one call, from Python
#   from src.pipeline import fault_conditioned_graph
#   data = fault_conditioned_graph("build/c17_techmap.json", "G16", "SA0")

# all 11 ISCAS-85 circuits x 5 flows, checked against the .bench files
python scripts/iscas85_sweep.py              # -> results/iscas85_sweep.{md,json}

# full pipeline + every report, on c17 with a fault on the fanout stem
python -m src.inspect_graph --verilog circuits/c17.v --flow techmap \
       --fault G11:SA1 --exhaustive

# the canonical published ISCAS-85 netlist (6 NANDs), branch fault
python -m src.inspect_graph --flow nand --fault G22:SA0

# the per-gate-type node schema, for ablation
python -m src.inspect_graph --fault G11:SA0 --schema typed

# the awkward circuit: multi-bit ports, MUX, XOR, a tied output
python -m src.inspect_graph --verilog circuits/mux_xor.v --fault sel:SA1

# tests
python -m pytest tests -q

# Stage 3, the HGAT encoder (details in HGAT.md)
#   from src.hgat import HGATEncoder
#   enc = HGATEncoder.for_data(data); H = enc(data)      # [num nodes, 64]
python scripts/hgat_sweep.py                 # -> results/hgat_sweep.md
python scripts/hgat_mutants.py               # -> results/hgat_mutants.md
python scripts/hgat_probe.py                 # -> results/hgat_probe.md (~45 min CPU)

# Stage 3.5, the shared-weight encoder (HGAT.md §7)
#   enc = HGATEncoder.for_data(data, num_steps=32, shared_weights=True, input_injection=True)
python scripts/hgat_depth_probe.py --experiment depth --seeds 0 1 2   # -> results/hgat_depth_depth.md
python scripts/hgat_depth_probe.py --experiment cones --seeds 0 1 2   # -> results/hgat_depth_cones.md
python scripts/hgat_runtime.py --out results/hgat_runtime_cpu       # -> results/hgat_runtime_cpu.md (--device cuda:0 for a GPU)

# Stage 4, direct test-vector synthesis (Stage4.md)
python scripts/stage4_build.py --jobs 4                 # PODEM targets -> build/stage4/*.pt
python scripts/stage4_train.py --baselines-only         # random / all-0 / all-1 -> results/stage4/baselines.json
python scripts/stage4_train.py --variant hgat --loss full --seed 0 --device cuda:0
python scripts/stage4_report.py                         # -> results/stage4/summary.md

# Stage 5, exact-reward PPO from model F (Stage5.md section 16 has every command)
python scripts/stage5_ppo.py --seed 0 --iters 400 --lr 3e-5 --kl-ref 0.1 --no-final --tag _kl0.1
python scripts/stage5_eval.py --name ppo_kl0.1_s0_bestdet --ckpt results/stage5/ckpt/ppo_critic_400_s0_kl0.1_bestdet.pt
python scripts/stage5_compare.py --ppo ppo_kl0.1 --extra slctl ppo_noanchor ppo_frozen_kl0.1

# Stage 6, generalization (Stage6.md section 13 has every command)
python scripts/stage6_build.py --jobs 2 --faults 400 --limit 200     # generated circuits + PODEM targets
python scripts/stage6_train.py --encoder topo --data syn -- --head independent --loss care --surrogate 0.1 \
    --surrogate-sim cpu --surrogate-one-circuit --steps 5000 --seed 0  # CA, the new baseline
python scripts/stage6_compare.py

# Stage 7 (Stage7.md "Reproduce" has every command)
python scripts/stage7_build.py --what native_synth x7 v7 v7der reflow iscas_maps --jobs 2
python scripts/stage7_train.py --data vocab -- --head independent --loss care --surrogate 0.1 \
    --surrogate-sim cpu --surrogate-one-circuit --steps 5000 --snapshots 1250,2500,3750 --seed 0
python scripts/stage7_eval.py --mode val && python scripts/stage7_select.py --phase 2
python scripts/stage7_eval.py --mode test && python scripts/stage7_report.py
```

`--fault` takes `NODE:SA0` / `NODE:SA1` for a stem fault and `SRC->DST:SA1` for
a branch fault. Yosys writes its JSON, its `.ys` script and its log into
`build/`, so every run is reproducible by hand.

---

## Design decisions

### 1. The synthesis flow is a research variable

Yosys is free to restructure logic, and restructuring changes the **fault
universe**: a stuck-at list is defined on the netlist you actually have, not on
the RTL you wrote. On c17, `abc -g AND,OR,NAND,NOR,XOR,XNOR` turns six NANDs
into one AND, four NANDs and one OR. Same function, different fault sites. So
the flow is named, its script is saved, and the tests prove every flow is still
functionally equivalent to the source.

| `--flow` | Yosys does | c17 becomes | net names |
|---|---|---|---|
| `techmap` *(default)* | no `abc` at all | 6 AND + 6 NOT, 19 nodes | **all preserved** |
| `gates` | `abc -g AND,OR,NAND,NOR,XOR,XNOR` | 1 AND + 4 NAND + 1 OR, 13 nodes | lost |
| `nand` | `abc -g NAND` | **6 NAND, 13 nodes — the published netlist** | lost |
| `aig` | `abc -g AND` | 6 AND + 7 NOT, 20 nodes | lost |
| `coarse` | no `techmap` either: word-level `$and`, `$not`, `$mux`, ... | 6 AND + 6 NOT, 19 nodes | **all preserved** |

`techmap` is the default because it changes nothing and keeps `G10, G11, G16,
G19`, so a fault site has the name the benchmark gives it.

`circuits/c17_gates.v` instantiates Yosys's own `$_NAND_` six times, so under
`techmap` the graph **is** the published netlist (13 nodes, 14 DRIVE edges)
**and** every net keeps its ISCAS name. That is the reference c17 for the
graph-construction tests and the default of `inspect_graph.py`.

### 2. One node type, two relations

`to_heterodata(..., schema="unified")` uses a single node type carrying gate
type as a feature, and puts all the heterogeneity in the relations. The long
argument is at the top of `src/dataset.py`; the short version:

* the paper's attention logit indexes `W_r` and `a_r` by **relation**, and lets
  gate type in through `phi(t_i, t_j)`, a type-pair embedding. One node type
  plus type features is a literal transcription of that. Per-gate-type node
  types silently give every `(src type, relation, dst type)` triple its own
  weight block, which is a different and much larger model.
* attention normalises within a relation triple. Split the nodes by type and
  many neighbourhoods have size one, where softmax returns a constant 1.0 and
  carries no information. On six-NAND c17 the typed schema already needs
  6 relation triples instead of 2.
* a new cell type should widen a one-hot, not change the architecture.
* Stage 03's adversary is a pointer network over `|V| x 2` actions, so it wants
  node `i` to be row `i`.

`schema="typed"` is implemented and tested anyway, so the choice can be
ablated rather than asserted.

### 3. DRIVE and JUSTIFY are not one undirected edge

```
G1  --drive-->    n9        signal propagation, the D-frontier direction
n9  --justify-->  G1        backward requirement: what must G1 do for me?
```

`JUSTIFY` is the exact, column-for-column reversal of `DRIVE`, and
`check_heterodata()` refuses a graph where it is not. They are separate
relations so the encoder can learn separate projections for them, which is the
anisotropy the paper's Flaw 2 is about. The circuit is a DAG, so no edge is
ever its own reverse.

### 4. A fault is on a wire, not on a gate

Net `G11` in c17 feeds two gates. `G11` stuck-at-1 at the **stem** is a
different fault from the `G11 -> G16` **branch** stuck-at-1, and classical fault
lists count both. So `Fault(node, stuck_at, branch_to=None)` names a driver and
optionally one successor.

That distinction is carried where it belongs:

* **node features** mark the site and its polarity (`fault_present`,
  `fault_sa0`, `fault_sa1`) plus cone membership (`in_fanin_cone`,
  `in_fanout_cone`);
* **edge features** mark the faulty wires exactly (`is_faulted_wire`): a stem
  fault poisons every branch of the net, a branch fault poisons one.

Counting sites this way gives **34 stuck-at faults over 17 sites** on the
canonical 6-NAND c17, the uncollapsed total the ISCAS-85 literature reports.

Fault information enters through a swappable `FaultEncoder`, so richer schemes
(learned fault embeddings, distance-to-site, D-frontier hints, SCOAP-weighted
cones) drop in without touching the graph code.

### 5. Fault cones

`fault_cone(g, fault)` returns `FI(s)` and `FO(s)`:

* `FI` — everything that can influence the site. Excitation is a *backward*
  problem, so this is the cone justification has to work in.
* `FO` — everything the site can influence. Propagation happens here, and
  `observable_outputs()` empty means the fault is structurally redundant.

For a branch fault `FO` starts at the successor, because the driver is upstream
of the faulty wire. `FI u FO` is the truncation the paper's Stage 01 calls for;
this stage identifies the cones, it does not yet slice the graph to them.

`get_fanin_cone(g, node)` / `get_fanout_cone(g, node)` give the same cones for
any node by id or name, with no fault attached.

### 6. Normalisation is its own layer, and it splits words into bits

`src/normalize.py` is the only file that knows how Yosys spells a gate. Three
spellings arrive in practice: fine-grained primitives (`$_NAND_`), word-level
cells (`$and`, `$not`, `$reduce_xor`, `$mux`, written when a JSON skips
`techmap`), and library cells (`NAND2X1`). All map onto one fixed vocabulary.

Naming is not enough for word-level cells. A 2-bit `$and` is **two** AND gates
sharing one cell record; one node for it would own two output nets and merge
two unrelated fault sites. `lower_coarse_cells` splits it into one single-bit
cell per output bit (with Yosys's zero/sign extension applied), and each slice
remembers its original cell and bit (`Node.yosys_name`, `Node.yosys_bit`).
Reduction cells become one n-input gate (`$reduce_xor` of 4 bits is a 4-input
XOR, `$logic_not` of 4 bits a 4-input NOR). Anything that is not exactly one
gate per bit (`$add`, `$eq`, `$logic_and` of words) is typed `UNKNOWN`, or
refused if multi-output, never guessed. Library names are matched strictly, so
`NAND3BX1` (an inverted input) is `UNKNOWN`, not silently `NAND`.

### 7. Node features are deterministic and scale-free

| columns | meaning |
|---|---|
| `type=PI` ... `type=UNKNOWN` (22) | one-hot of the normalised node type |
| `is_primary_input`, `is_primary_output` | boundary role |
| `fanin_log1p`, `fanout_log1p` | `log(1 + degree)` |
| `fault_present`, `fault_sa0`, `fault_sa1` | the site, and its polarity one-hot |
| `in_fanin_cone`, `in_fanout_cone` | membership of FI(s), FO(s) |

Fault polarity is a one-hot pair, not one `fault_type` scalar: SA0 is
`(1, 0)`, SA1 is `(0, 1)`, no fault is `(0, 0)`, so "no fault" is the zero
default and SA0 is not confused with it. Degrees are log-scaled by a fixed
function rather than divided by the graph's maximum, so the same gate gets the
same features in c17 and in c7552; exact integer degrees stay on the
HeteroData as `fanin` / `fanout`. Nothing is learned and nothing is random:
building the same graph twice gives bit-identical tensors (tested).

---

## Graph construction checklist

The build-plan spec for this step, item by item. Every row is a test that
compares against an exact, hand-stated expectation.

| # | requirement | where | tests |
|---|---|---|---|
| 1 | chain `A -> G1 -> G2 -> Y` | `build_graph` | `test_toy_netlists::test_1_simple_chain` |
| 2 | fan-out, no duplicated driver | `build_graph` | `test_2_fanout_*`, `test_2b_two_readers_of_one_net_are_never_connected` |
| 3 | `A, B -> G1` on distinct pins | `build_graph` | `test_3_multiple_inputs` |
| 4 | PI / PO detection | `Node.is_primary_input/output` | `test_4_primary_inputs_and_outputs` (unused PI, PI->PO, gate both observed and consumed, two POs on one net, tied PO) |
| 5 | DRIVE correctness | `dataset.to_heterodata` | `test_5_drive_is_exactly_the_signal_flow`, `test_connectivity_matches_the_netlist` |
| 6 | JUSTIFY correctness | same | `test_6_justify_is_exactly_the_reverse`, `test_justify_is_the_exact_reversal_of_drive` |
| 7 | SA0 | `Fault.on`, `IndicatorFaultEncoder` | `test_7_stuck_at_0` (5 spellings) |
| 8 | SA1 | same | `test_8_stuck_at_1` |
| 9 | fan-in cone | `get_fanin_cone` | `test_9_fanin_cone`, `test_cones_agree_with_networkx` |
| 10 | fan-out cone | `get_fanout_cone` | `test_10_fanout_cone`, `test_only_the_fanout_cone_can_ever_change` |
| 11 | fault cone `FI u FO` | `fault_cone(...).union` | `test_11_fault_cone_is_fanin_union_fanout` |
| 12 | complete c17 | `circuits/c17_gates.v` | `test_c17_complete.py`: exact node set, the 14 bench edges, 14 reversed, pin order, hand-computed cones for 6 sites x 2 polarities, abc and techmap c17 isomorphic to it |

---

## Yosys behaviour that bites

Found while building this; each one is handled and tested.

* **A shared net is not an edge between its readers.** Connectivity goes
  through net *bits*: one driver per bit, one edge per reading pin. Two gates
  that read the same wire are siblings and never get an edge between them.
* **Word-level cells are multi-bit.** A JSON written before `techmap` has
  `$and` cells 2+ bits wide (`mux_xor`); see decision 6.
* **Gate primitives need `read_verilog -icells`.** Without it, instantiating
  `\$_NAND_` in Verilog reads as an unknown user module and `hierarchy -check`
  fails.
* **`abc` renames internal nets** (`G10` becomes `n9`) and `abc -dress`, which
  claims to restore names, turned c17 into `$lut` cells instead. Hence
  `c17_gates.v`.
* **The flow changes the fault universe, a lot.** c499 has 1,002 uncollapsed
  faults under `techmap` and 2,968 under `nand` (each XOR becomes a NAND
  cluster). A fault list is only meaningful together with its flow.
* **Yosys keeps every name a net ever had** (ports, aliases, `buf`). Names are
  attached per bit, so aliases never create extra nodes, and a buffer from
  `.bench` disappears into a plain connection.
* **An input can also be an output** (c2670, c7552). A Verilog port cannot
  have both directions, so the `.bench` converter renames the output port and
  the PO node is driven straight by the PI node.
* **The name-preserving flows inflate logic depth.** c432 is 17 gate levels in
  its `.bench`, but 51 levels as a `techmap` graph: each NAND becomes AND -> NOT,
  and a 9-input gate becomes a *linear chain* of 2-input cells, not a balanced
  tree. c6288 reaches 240. `gates` (abc) brings c432 back to 27. An HGAT's
  receptive field, i.e. its number of message-passing layers, has to be chosen
  per flow.
* **PyG silently drops `None` attributes**, so "unknown flow" is `""`.

---

## ISCAS-85: does it hold beyond c17?

`scripts/iscas85_sweep.py` runs all eleven ISCAS-85 circuits through every
flow (55 graphs). Each is checked against its own `.bench` file, evaluated
directly with no Yosys and no graph code: 2,048 random patterns compared at
every primary output **and every internal node that kept a bench name**
(27,379 node comparisons in all), plus 200 sampled faults per graph (10,208 in
all) checked for cone correctness against networkx, for "no change outside
FO(s)" under faulty simulation, and for exactly-right fault columns in the
HeteroData. **55 / 55 graphs pass, zero mismatches anywhere.** The `techmap`
rows (full table in `results/iscas85_sweep.md`):

| circuit | PI | PO | nodes | DRIVE = JUSTIFY | max fan-out | depth | faults | named nets checked | sampled faults checked | random-pattern detected |
|---|---|---|---|---|---|---|---|---|---|---|
| c17 | 5 | 2 | 19 | 20 | 2 | 7 | 46 | 13 | 46 | 100% |
| c432 | 36 | 7 | 325 | 462 | 19 | 51 | 1,100 | 188 | 200 | 100% |
| c499 | 41 | 32 | 273 | 424 | 8 | 16 | 1,002 | 243 | 200 | 99% |
| c880 | 60 | 26 | 567 | 834 | 8 | 41 | 1,930 | 410 | 200 | 100% |
| c1355 | 41 | 32 | 993 | 1,456 | 8 | 44 | 3,466 | 555 | 200 | 100% |
| c1908 | 33 | 25 | 797 | 1,178 | 10 | 54 | 2,800 | 506 | 200 | 96% |
| c2670 | 233 | 140 | 1,414 | 1,897 | 21 | 28 | 4,274 | 1,071 | 200 | 84% |
| c3540 | 50 | 22 | 1,475 | 2,463 | 21 | 60 | 5,576 | 1,028 | 200 | 98% |
| c5315 | 178 | 123 | 2,714 | 4,309 | 42 | 63 | 9,664 | 1,881 | 200 | 98% |
| c6288 | 32 | 32 | 4,496 | 6,801 | 16 | 240 | 16,452 | 2,416 | 200 | 100% |
| c7552 | 207 | 108 | 3,609 | 5,477 | 115 | 52 | 12,748 | 2,605 | 200 | 92% |

The last column is a sanity signal, not a result: c2670 and c7552 are the
circuits the literature calls random-pattern resistant, and they are the two
that 2,048 random vectors leave most faults undetected on.

---

## What the tests actually check

674 tests, all five flows against c17, c17_gates and mux_xor, plus the
hand-built netlists and a fast ISCAS-85 slice. A mutation check (eight planted
bugs: readers of a shared net wired together, JUSTIFY un-reversed, JUSTIFY
merged into an undirected relation, SA0/SA1 columns swapped, fan-out cone
truncated, wires on the wrong pins, a word-level cell left unsplit, wrong
extension bit) killed all eight. The ones that carry weight:

| Test | Why it has teeth |
|---|---|
| `test_graph_computes_the_source_function` | simulates every input pattern and compares against a reference written **from the ISCAS-85 equations in plain Python**. Wrong port order, pin naming, edge direction, gate typing, constant handling or bit splitting would all show up here. |
| `test_every_flow_yields_the_same_circuit` | four structurally different netlists, one truth table. |
| `test_connectivity_matches_the_netlist` | re-derives the wiring straight from the Yosys JSON without using `graph_builder`, so agreement is evidence and not a tautology. |
| `test_cones_agree_with_networkx` | cones checked against `nx.ancestors` / `nx.descendants` for every fault. |
| `test_only_the_fanout_cone_can_ever_change` | every fault x every pattern, simulated good and faulty: nothing outside `FO` may differ. This is the property cone truncation *relies* on, checked against ground truth rather than against our own traversal. |
| `test_canonical_c17_has_34_stuck_at_faults` | the published number. |
| `test_justify_is_the_exact_reversal_of_drive` | column for column, in both schemas. |
| `test_toy_netlists.py` | hand-written Yosys JSON for a chain, a fan-out, a two-input gate, a reconvergent diamond and every PI/PO corner case; exact node and edge sets, not counts. |
| `test_c17_complete.py` | the 14 edges of the published c17, its pin order, hand-computed cones for six sites, and `abc`/`techmap` c17 proven isomorphic to it. |
| `test_graph_matches_the_bench_at_every_named_net` | c432 and c880 against their `.bench` files at every surviving internal net. |
| `test_word_simulator_matches_the_scalar_one_everywhere` | the bit-parallel oracle the sweep uses agrees with the scalar one on every node, pattern and fault. |

`circuits/mux_xor.v` exists only to keep the pipeline honest: multi-bit ports,
XOR and MUX (whose pins are *not* interchangeable), an output tied to a
constant, and an output wired straight from an input. c17 has none of these.

---

## Files

| Path | What it is |
|---|---|
| `circuits/c17.v` | ISCAS-85 c17, written behaviourally so Yosys has real work to do |
| `circuits/c17_gates.v` | ISCAS-85 c17 as six `$_NAND_` instances: the published netlist, names kept |
| `circuits/mux_xor.v` | the awkward circuit described above |
| `circuits/iscas85/*.bench` | all eleven ISCAS-85 netlists (from `ispras/hdl-benchmarks`) |
| `src/yosys_parser.py` | Yosys driver, flow table, JSON to `Netlist` |
| `src/normalize.py` | gate vocabulary, Yosys/library type to vocabulary, word-to-bit splitting |
| `src/graph_builder.py` | `Netlist` to `CircuitGraph`, node records, cones, structural features |
| `src/fault.py` | `Fault` / `Fault.on`, fault lists, `fault_cone`, `FaultEncoder` |
| `src/dataset.py` | `to_heterodata`, both schemas, `CircuitFaultDataset` |
| `src/pipeline.py` | `fault_conditioned_graph(json or verilog, node, "SA0")`, one call |
| `src/simulate.py` | scalar and bit-parallel good/faulty simulators — **validation oracles only** |
| `src/bench.py` | `.bench` reader, `.bench` to Verilog, and an independent `.bench` evaluator |
| `inspect_graph.py` | prints nodes, DRIVE, JUSTIFY, fault, cones and HeteroData for one fault |
| `src/inspect_graph.py` | the longer report: Yosys summary, logic levels, testability |
| `scripts/iscas85_sweep.py` | every ISCAS-85 circuit x every flow, checked against its `.bench` |
| `src/hgat.py` | **Stage 3 / 3.5**: `HGATLayer`, `HGATEncoder` (stacked, or one shared block run K times, optional input injection), `segment_softmax` (see `HGAT.md`) |
| `src/probes.py` | **Stage 3 / 3.5**: exact label oracles (levels, SCOAP, side inputs, cone classes and hop distances) — **probe labels only, never features** |
| `src/oversmoothing.py` | **Stage 3.5**: collapse diagnostics over the per-step states |
| `scripts/hgat_sweep.py` | **Stage 3**: the encoder on every ISCAS-85 circuit x every flow |
| `scripts/hgat_mutants.py` | **Stage 3 / 3.5**: plants 30 bugs in a copy of the prototype, checks the tests kill them |
| `scripts/hgat_probe.py` | **Stage 3**: trains encoder + linear probes, scores held-out circuits, relation ablations |
| `scripts/hgat_depth_probe.py` | **Stage 3.5**: the same probe by distance band, K = 4 to 64, with and without the cone flags |
| `scripts/hgat_runtime.py` | **Stage 3.5**: encoder cost against K, CPU or GPU |
| `src/podem.py` | **Stage 4**: PODEM over any `CircuitGraph` (three-valued good/faulty pairs) — the offline **teacher**, never inside the model |
| `src/vector_policy.py` | **Stage 4**: `VectorPolicy` = Stage 3.5 encoder + shared per-PI MLP head, `vector_loss`, `decode` |
| `src/vector_data.py` | **Stage 4**: validated (circuit, fault, PI order, target) examples, site-level splits, batching, detection scoring, failure classes |
| `scripts/stage4_build.py`, `stage4_train.py`, `stage4_report.py` | **Stage 4**: dataset, training + evaluation + ablations, tables |
| `src/ppo_atpg.py` | **Stage 5**: whole-vector Bernoulli policy, exact reward (bit-parallel simulator), detached critic, PPO-clip, collapse rule, validation-only selection |
| `scripts/stage5_ppo.py`, `stage5_eval.py`, `stage5_compare.py`, `stage5_failures.py`, `stage5_sl_control.py`, `stage5_latency.py`, `stage5_report.py` | **Stage 5**: trainer, one evaluation protocol for every system, paired statistics, exact near-miss analysis, compute-matched supervised control, cost, tables |
| `src/topo_encoder.py`, `src/synth_circuits.py`, `src/circuit_stats.py` | **Stage 6**: forward/backward topological-sweep encoder, the 8 generated circuit families, depth / cone / fault features |
| `scripts/stage6_build.py`, `stage6_train.py`, `stage6_audit.py`, `stage6_failures.py`, `stage6_failure_tables.py`, `stage6_ksweep.py`, `stage6_latency.py`, `stage6_compare.py` | **Stage 6**: generated-circuit data, trainer (encoder / data swap on Stage 4.5's loop), split + leakage audit, exact failure classes, K diagnostic, latency, paired tables |
| `results/` | sweep, mutation and probe outputs (`*.md` are the tables) |
| `build/` | generated JSON, `.ys` scripts and logs |

---

## Deliberately not here

The adversary, Gumbel-Softmax, multi-step episodes, any search or classical fallback at inference
(Stage 5's PPO is a one-step bandit; its best-of-M numbers are reported as an explicit search),
hierarchical pooling, cone slicing, logic depth and SCOAP controllability /
observability *features*. (SCOAP and logic levels now exist in `src/probes.py`,
but only as probe labels; they are never fed to the encoder.) The feature
registry in `graph_builder.py` (`STRUCTURAL_FEATURES`) and the `FaultEncoder`
interface are the two seams where features arrive.

## Known limits

* **Combinational only.** A sequential cell raises `SequentialCircuitError`
  rather than being silently mis-parsed. Full scan is assumed.
* **Single-output cells only.** Word-level bitwise cells are split per bit
  first; a genuinely multi-output cell (an adder, say) raises.
* **The fault universe follows the flow.** Under `techmap` an ISCAS NAND is
  AND -> NOT, so its fault list is not the published one (c17: 46 faults, not
  34). `c17_gates.v` gives the published list for c17; doing the same for the
  larger circuits needs n-input NAND/NOR cells, i.e. a liberty-mapped flow.
* Exhaustive simulation is capped at 20 primary inputs, deliberately.
* Cells outside the known vocabulary map to `UNKNOWN` and cannot be simulated,
  though they still parse and graph correctly.

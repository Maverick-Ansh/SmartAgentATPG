# Stage 01 — REPRESENT

The circuit-to-encoder front end of **MARL–HGAT**, the architecture proposed in
`../paper/survey_full.tex` (§ "Stage 01 — Represent"). It answers exactly one
question:

> given a Verilog netlist and a stuck-at fault, what is the structured object an
> HGAT should consume?

Nothing here learns anything. There is no PPO, no adversary, no Gumbel-Softmax,
no test-vector generator. Those are Stages 02 and 03 and they are deliberately
absent. The deliverable is `HeteroData(G, fault)`, and the bar is correctness,
not speed.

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

`techmap` is the default because it changes nothing and keeps `G10, G11, G16,
G19`, so a fault site has the name the benchmark gives it.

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

---

## What the tests actually check

342 tests, all four flows against both circuits. The ones that carry weight:

| Test | Why it has teeth |
|---|---|
| `test_graph_computes_the_source_function` | simulates every input pattern and compares against a reference written **from the ISCAS-85 equations in plain Python**. Wrong port order, pin naming, edge direction, gate typing, constant handling or bit splitting would all show up here. |
| `test_every_flow_yields_the_same_circuit` | four structurally different netlists, one truth table. |
| `test_connectivity_matches_the_netlist` | re-derives the wiring straight from the Yosys JSON without using `graph_builder`, so agreement is evidence and not a tautology. |
| `test_cones_agree_with_networkx` | cones checked against `nx.ancestors` / `nx.descendants` for every fault. |
| `test_only_the_fanout_cone_can_ever_change` | every fault x every pattern, simulated good and faulty: nothing outside `FO` may differ. This is the property cone truncation *relies* on, checked against ground truth rather than against our own traversal. |
| `test_canonical_c17_has_34_stuck_at_faults` | the published number. |
| `test_justify_is_the_exact_reversal_of_drive` | column for column, in both schemas. |

`circuits/mux_xor.v` exists only to keep the pipeline honest: multi-bit ports,
XOR and MUX (whose pins are *not* interchangeable), an output tied to a
constant, and an output wired straight from an input. c17 has none of these.

---

## Files

| Path | What it is |
|---|---|
| `circuits/c17.v` | ISCAS-85 c17, written behaviourally so Yosys has real work to do |
| `circuits/mux_xor.v` | the awkward circuit described above |
| `src/yosys_parser.py` | Yosys driver, flow table, JSON to `Netlist` |
| `src/graph_builder.py` | `Netlist` to `CircuitGraph`, gate-type vocabulary, structural features |
| `src/fault.py` | `Fault`, fault lists, `fault_cone`, `FaultEncoder` |
| `src/dataset.py` | `to_heterodata`, both schemas, `CircuitFaultDataset` |
| `src/simulate.py` | two-valued good/faulty simulator — **validation oracle only** |
| `src/inspect_graph.py` | the CLI that prints all of the above |
| `build/` | generated JSON, `.ys` scripts and logs |

---

## Deliberately not here

PPO, the adversary, Gumbel-Softmax, the test-vector generator, the HGAT itself,
hierarchical pooling, cone slicing, logic depth and SCOAP controllability /
observability features. The feature registry in `graph_builder.py`
(`STRUCTURAL_FEATURES`) and the `FaultEncoder` interface are the two seams where
those arrive.

## Known limits

* **Combinational only.** A sequential cell raises `SequentialCircuitError`
  rather than being silently mis-parsed. Full scan is assumed.
* **Single-output cells only.** Multi-output cells raise.
* Exhaustive simulation is capped at 20 primary inputs, deliberately.
* Cells outside the known vocabulary map to `UNKNOWN` and cannot be simulated,
  though they still parse and graph correctly.

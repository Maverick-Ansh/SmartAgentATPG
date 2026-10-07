# Stage 3 — ENCODE: the relation-aware HGAT

```
HeteroData(G, fault)  ->  HGATEncoder  ->  node embeddings [N, d]
   (Stage 2, unchanged)     src/hgat.py
```

This is the paper's Stage 02 (Encode), Stage 3 of the build plan. It turns the
fault-conditioned graph from Stage 2 into one embedding per node, and it
proves, before any policy sits on top, that those embeddings carry the circuit
and the fault. There is no PPO, no reinforcement learning, no adversary, no
vector generator, no Gumbel-Softmax, no reward and no RLHF here.

```python
from src.pipeline import fault_conditioned_graph
from src.hgat import HGATEncoder

data = fault_conditioned_graph("build/c17_gates_techmap.json", "G16", "SA0")
enc = HGATEncoder.for_data(data)              # 4 layers, 32 per relation, 1 head
H = enc(data)                                 # [13, 64]
H, att = enc(data, return_attention=True)     # att[layer]["drive"] = (edge_index, alpha)
```

The Stage 2 graph format is untouched. The encoder reads
`data["node"].x`, `data["node"].node_type`,
`data["node", "drive", "node"].edge_index` and
`data["node", "justify", "node"].edge_index`, plus `edge_attr` only if asked.
A PyG `Batch` of graphs works the same way (tested).

---

## 1. The equation, and how it is transcribed

From the paper (Eq. att-logit, att, hgat):

```
e^r_ij     = LeakyReLU( a_r^T [ W_r h_i || W_r h_j || phi(t_i, t_j) ] )
alpha^r_ij = exp(e^r_ij) / sum_{k in N_r(i)} exp(e^r_ik)
h'_i       = ||_{r in {drive, justify}}  sigma( sum_{j in N_r(i)} alpha^r_ij W_r h_j )
```

`HGATLayer` is exactly these three lines. Node i is the one being updated
and j a neighbour sending it a message, so with PyG's `(source, target)`
edges, `N_r(i) = { j : (j, i) in E_r }`:

| relation | edge | `N_r(i)` is | information moves | what it means in ATPG |
|---|---|---|---|---|
| DRIVE | driver -> reader | the fan-in of i | forward, PI -> PO | a fault effect travelling to an output |
| JUSTIFY | reader -> driver | the fan-out of i | backward, PO -> PI | a requirement travelling back ("my reader needs me at 1") |

Per relation the layer owns `W[r]` (a bias-free `Linear`) and `a[r]`, one
vector per head laid out as `[ target | neighbour | phi | edge ]`, the same
order as the concatenation in the equation. The dot product
`a_r^T [W_r h_i || W_r h_j || ...]` splits into a sum of per-node scores,
so each node's two scores are computed once, not once per edge. The softmax
(`segment_softmax`, eight lines, written out rather than imported) runs over
the edges that enter one node within one relation. Its output is checked
against `torch_geometric.utils.softmax`.

Output layout: per relation the heads are concatenated, then the relations,
in order. With the defaults (hidden 32, 1 head), columns 0–31 of a layer's
raw output are the DRIVE block and 32–63 the JUSTIFY block
(`enc.relation_block(...)` slices them).

## 2. Design decisions

### 2.1 DRIVE and JUSTIFY never share anything

Separate `W_r`, separate `a_r`, separate output blocks. Block 0 of `h'_i` is
a function of `W_drive` and `a_drive` only, and the tests check that a
gradient on that block leaves `W_justify` and `a_justify` exactly zero.
`tie_relations=True` makes the two relations share one `W` and one `a`. It
exists only for the ablation below and is never the default.

### 2.2 phi is an ordered type pair, per layer, in the logit only

`phi` is a learned table with one row per **ordered** pair (type of i, type
of j): "a NAND reading a PI" is a different row from "a PI read by a NAND".
There is one table per layer, shared by that layer's relations, and each
relation reads it through its own slice of `a_r`. It only enters the
attention logit, so the node features stay the fixed Stage 2 vector and no
learned embedding is added to the input. `type_dim=0` removes it.

A property worth knowing: **softmax over one neighbour is always 1.0**. A NOT
gate has one driver, so neither `a_drive` nor `phi` can change what it hears.
Attention can only re-weight a node with two or more neighbours in a
relation. That is why gate type also has to be in the node features, which
Stage 2 already does with the type one-hot.

### 2.3 The encoder adds a residual path, because the equation forgets the node

The equation has no self term: `h'_i` is built only from i's neighbours. So
in the bare equation the fault site's own `fault_present` bit leaves it after
one layer, a PI's DRIVE block is always `sigma(0) = 0` (no drivers), and a
PO's JUSTIFY block is always 0 (no readers). A test pins this down: with the
residual off, perturbing node k's input changes its neighbours' outputs and
**not its own**.

`HGATEncoder` therefore computes `h <- LayerNorm(skip(h) + layer(h))`, where
`skip` is a bias-free linear map when the width changes (only in layer 1:
31 features -> 64) and the identity after that. `residual=False, norm=False`
gives the bare equation stacked. Dropout on features and on attention
coefficients exists and defaults to 0.

### 2.4 Edge features are off by default, and when on they also go into the message

Stage 2 puts `[dst_pin_index, is_faulted_wire]` on every edge. The paper's
equation does not use them, so the default doesn't either. That is safe
because **node features alone already separate every fault**. No two faults
in the fault list produce the same `x`, over c17–c1355 x 5 flows (25 graphs,
0 collisions), and the encoder output is distinct for every one of c17's 34
and c432's 1,100 faults (tested) and for every sampled fault in all 55 sweep
graphs.

With `edge_dim=2`, `e_ij` is appended inside the logit and **also** added to
the message (`W_r h_j + U_r e_ij`). In the logit alone, a faulted wire into a
NOT gate would be invisible, for the single-neighbour reason in 2.2. A test
checks that the flag reaches a NOT gate when the option is on, and changes
nothing when it is off.

### 2.5 Unified schema only

The encoder refuses `schema="typed"` with a message saying why. The unified
schema (one node type, the two relations) is the literal reading of the
equation, see decision 2 in `README.md`.

### 2.6 Depth is a per-flow decision, and 4 layers is not enough (see §5)

A node's embedding can only depend on nodes within `num_layers` hops. The
default is 4 so the unit tests and the sweep stay fast. The probe uses 6.
Neither covers a real fault cone, and that is the main open question this
stage hands to the next one.

## 3. What the tests check

`tests/test_hgat.py`, 86 tests, about 70 s on CPU. Each claim is checked
against something other than `hgat.py`.

| claim | test | checked against |
|---|---|---|
| the layer **is** the equation | `test_layer_is_the_equation` (4 configs x 3 faults), `test_the_equation_holds_on_a_flow_with_wide_gates` | a node-by-node loop over the `CircuitGraph`'s own edge list, softmax over a Python list |
| softmax is per (relation, target) and stable | `test_segment_softmax_matches_pyg`, `..._survives_huge_logits`, `test_attention_is_a_distribution_per_relation_and_target` | PyG's softmax; logits of ±1e4 |
| DRIVE hears the fan-in, JUSTIFY the fan-out | `test_drive_hears_the_fanin_and_justify_hears_the_fanout` | `CircuitGraph.predecessors` / `successors` |
| no neighbours means an exact zero block | `test_empty_neighbourhood_is_an_exact_zero_block` | PIs (no drivers), POs (no readers) |
| attention depends on the attending node, not only its neighbours | `test_attention_depends_on_the_target_not_only_its_neighbours` | without LeakyReLU, softmax(s_i + s_j) = softmax(s_j) and the target's state cancels |
| sigma is applied per relation block | `test_each_relation_block_lies_in_the_range_of_sigma` (elu, relu, tanh) | the activation's range, under inputs scaled x50 |
| parameters mean what the docs say | `test_a_r_is_laid_out_target_then_neighbour`, `test_phi_row_is_receiver_type_then_sender_type` | target-half-only `a_r` gives uniform attention; lighting one `phi` row (NAND attending, PI sending) moves G16's attention onto G2 |
| separate parameters, separate blocks | `test_relations_own_separate_parameters`, `test_gradient_respects_the_relation_blocks`, `test_perturbing_justify_weights_leaves_the_drive_block_alone`, `test_full_loss_trains_both_relations_in_every_layer` | storage pointers; exact-zero gradients |
| direction is semantics | `test_direction_is_semantics` | with tied weights, swapping the edge sets gives exactly the block-swapped output; with separate weights it gives something else |
| information travels exactly `L` hops | `test_receptive_field_is_exactly_num_layers_hops` (3 depths x 4 sites) | BFS: the set of changed rows **equals** the L-hop ball |
| DRIVE moves information forward, JUSTIFY backward | `test_drive_moves_information_forward_and_justify_backward` | BFS over successors / predecessors only |
| the bare equation forgets the node itself | `test_the_bare_equation_forgets_the_node_itself` | changed set = neighbours, node excluded |
| one direction is provably blind | `test_one_direction_is_provably_blind_where_two_are_not` | see below |
| it can learn depth both ways | `test_encoder_can_learn_depth_in_both_directions` | exact levels on c17, fitted to 100% |
| symmetries | `test_permutation_equivariance`, `test_edge_order_does_not_matter`, `test_a_batch_is_its_graphs_side_by_side` | permuted / shuffled / batched copies |
| every fault is distinguishable | `test_every_c17_fault_gets_its_own_embedding` (34), `test_every_c432_fault_gets_its_own_embedding` (1,100) | the fault list |
| a fault only moves nearby embeddings | `test_a_fault_changes_embeddings_only_near_it` | the 1-hop ball around every node whose fault features changed |
| input contract | `test_consumes_the_stage2_deliverable_unchanged`, `test_refuses_what_it_cannot_read`, `test_runs_on_every_flow_and_circuit` (15) | the input is not mutated; typed schema, missing relation and wrong width all raise |

**The blindness test, in words.** In c17, G1 and G6 are both primary inputs
with one reader each, so they have identical features and no drivers. A
drive-only encoder only ever sees a node's ancestors, so for **any weights**
it gives them the same embedding. But G1 is 3 gates from an output and G6 is
4 (G6 -> G11 -> G16 -> G23 -> PO). Likewise G10 and G19 look the same to a
justify-only encoder (descendants only), but sit at depth 1 and 2. So "how far
to an output" is invisible to DRIVE alone and "how deep from the inputs" is
invisible to JUSTIFY alone, while the two-relation encoder separates both
pairs. This is the paper's Flaw 2 argument made concrete on a 6-gate circuit.

`tests/test_probes.py`, 16 tests, checks the label oracles used by the probe
(§6): c17 levels and SCOAP worked out by hand, SCOAP against an independent
closed-form implementation on 6 ISCAS-85 (circuit, flow) pairs, depths equal to
the Stage 2 sweep's, and hand-checked side inputs for a stem and a branch fault.

## 4. Mutation check

A suite that never fails proves nothing, so `scripts/hgat_mutants.py` makes 18
one-line edits to a **copy** of `src/hgat.py` (the real file is never touched).
Each is a plausible wrong way to write an HGAT. The tests must fail on every
one. Results: `results/hgat_mutants.md` (full suite) and
`results/hgat_mutants_semantic.md` (behavioural tests only, see below).

Two runs:

* **full suite: 18 / 18 killed**, 13 of them first by `test_layer_is_the_equation`,
  which compares against a hand-written reference and so catches nearly any
  edit. That proves the layer computes the equation, but it hides whether the
  other tests have teeth.
* **behavioural tests only (`--semantic`, reference tests deselected):
  18 / 18 killed.** This is the run that matters. The first time it was run it
  killed **14 / 18**. The four survivors, and what was added for each:

  | survivor | why the behavioural tests missed it | test added |
  |---|---|---|
  | `no-leaky` | without LeakyReLU, softmax(s_i + s_j) = softmax(s_j): attention silently stops depending on the attending node, and nothing checked that it should | `test_attention_depends_on_the_target_not_only_its_neighbours` |
  | `no-activation` | a linear relation block passed every structural check | `test_each_relation_block_lies_in_the_range_of_sigma` |
  | `a-layout` | swapping the target and neighbour halves of `a_r` is a relabelling of random parameters, so behaviour is identical, but the docs (and anyone reading a learned `a_r`) would have them backwards | `test_a_r_is_laid_out_target_then_neighbour` |
  | `phi-unordered` | same: a transposed `phi` table is an equally good model whose rows mean the opposite of what the docs say | `test_phi_row_is_receiver_type_then_sender_type` |

  The last two are contract tests: they pin what each parameter *means*, which
  matters once someone inspects learned attention.

The behavioural run, mutant by mutant (`results/hgat_mutants_semantic.md`):

| mutant | what it breaks | killed | first failing test |
|---|---|---|---|
| `shared-W` | JUSTIFY reuses DRIVE's projection: one W for both directions | yes | `test_relations_own_separate_parameters` |
| `one-adjacency` | every relation reads the DRIVE edge set: direction collapsed | yes | `test_drive_hears_the_fanin_and_justify_hears_the_fanout` |
| `undirected` | each relation sees the union of both edge sets | yes | `test_drive_hears_the_fanin_and_justify_hears_the_fanout` |
| `reversed-messages` | messages flow target -> source: DRIVE hears the fan-out | yes | `test_attention_is_a_distribution_per_relation_and_target` |
| `global-softmax` | attention normalised over all edges of the relation, not per target | yes | `test_attention_is_a_distribution_per_relation_and_target` |
| `source-softmax` | attention normalised over the edges leaving a node, not entering it | yes | `test_attention_is_a_distribution_per_relation_and_target` |
| `self-message` | the message is the target's own state W_r h_i, not the neighbour's | yes | `test_full_loss_trains_both_relations_in_every_layer` |
| `no-phi` | the gate-type pair term is dropped from the logit | yes | `test_phi_row_is_receiver_type_then_sender_type` |
| `phi-unordered` | phi indexes the pair (t_j, t_i): NAND-reads-PI == PI-read-by-NAND swapped | yes | `test_phi_row_is_receiver_type_then_sender_type` |
| `a-layout` | a_r sliced in the wrong order: target and neighbour halves swapped | yes | `test_a_r_is_laid_out_target_then_neighbour` |
| `no-leaky` | LeakyReLU removed from the attention logit | yes | `test_attention_depends_on_the_target_not_only_its_neighbours` |
| `unstable-softmax` | the max shift removed: exp() of a raw logit | yes | `test_segment_softmax_sums_to_one_and_survives_huge_logits` |
| `sum-relations` | relations summed into one block instead of concatenated | yes | `test_empty_neighbourhood_is_an_exact_zero_block` |
| `no-activation` | sigma dropped: each relation block is linear in its messages | yes | `test_each_relation_block_lies_in_the_range_of_sigma[elu--1.0-inf]` |
| `edge-logit-only` | edge features enter the logit but not the message | yes | `test_edge_features_reach_a_single_input_gate_only_when_enabled` |
| `dropout-in-eval` | attention dropout also applied at evaluation time | yes | `test_eval_is_deterministic_and_dropout_only_acts_in_training` |
| `no-residual` | the skip path silently dropped | yes | `test_receptive_field_is_exactly_num_layers_hops[G3-1]` |
| `tie-ignored` | tie_relations accepted but ignored | yes | `test_tied_ablation_really_shares` |

## 5. ISCAS-85 sweep: it runs, and it cannot see the whole cone

`scripts/hgat_sweep.py`: all 11 circuits x 5 flows, untrained seeded encoder
(4 layers, hidden 32, 32,832 parameters), 50 sampled faults per graph.
**55 / 55 graphs pass**: finite output, attention sums to 1 within 2.5e-6 for
every (relation, target) with neighbours (and is absent where there are
none), and every sampled fault gets a distinct embedding. Full table:
`results/hgat_sweep.md`. The `techmap` rows:

| circuit | nodes | forward ms | train step ms | cone radius median / max | cone seen at L = 4 |
|---|---|---|---|---|---|
| c17 | 19 | 16 | 25 | 5 / 7 | 87% |
| c432 | 325 | 23 | 67 | 16 / 23 | 11% |
| c499 | 273 | 23 | 64 | 9 / 12 | 33% |
| c880 | 567 | 29 | 81 | 15.5 / 30 | 32% |
| c1355 | 993 | 36 | 64 | 22 / 29 | 9% |
| c1908 | 797 | 35 | 163 | 24 / 32 | 16% |
| c2670 | 1,414 | 52 | 223 | 12 / 23 | 38% |
| c3540 | 1,475 | 53 | 325 | 23 / 30 | 12% |
| c5315 | 2,714 | 101 | 207 | 15 / 38 | 31% |
| c6288 | 4,496 | 106 | 230 | 81 / 117 | 2% |
| c7552 | 3,609 | 96 | 430 | 18 / 29 | 26% |

*Cone radius* is the largest hop distance from the fault site to a node of its
fan-in cone (backward) or fan-out cone (forward). *Cone seen* is the fraction
of cone nodes within 4 hops of the site, i.e. the part of the cone that can
exchange any information with the site at all. Across all 55 graphs it ranges
from 1.8% (c6288 `coarse`) to 100% (c17 under `nand`/`gates`).

**This is the main finding of the sweep.** Graph construction already showed
that name-preserving flows inflate depth (c432: 17 bench levels, 51 under
`techmap`). Here is what that costs the encoder: with 4 layers, a fault on
c432 can "see" about a tenth of its own cone, and on the c6288 multiplier
about 2%. For a typical fault (the median radius) reaching the whole cone takes
9–24 layers on these circuits, 81 on c6288, and up to 117 for the worst fault. Forward time is small at every size (CPU, op-launch
bound), so depth is a modelling question, not a compute one. The options are
in §7.

## 6. Probe: what can the embeddings carry?

`scripts/hgat_probe.py`. The encoder plus **one linear head per task** is
trained on 6 circuits (c17, c432, c499, c880, c1355, c1908; 144 circuit-fault
pairs) and scored on 5 it never saw (c2670, c3540, c5315, c6288, c7552; 60
pairs, 165k node labels). `techmap` flow, 6 layers, hidden 32, 1,500 Adam steps,
3 seeds. Every label comes from an exact oracle in `src/probes.py` and **none
is an input feature**.

| task | label | needs |
|---|---|---|
| fwd level | min(longest path from a PI, 6), 7 classes | DRIVE |
| rev level | min(longest path to a PO, 6), 7 classes | JUSTIFY |
| side input | what propagating **this fault** needs the node to hold: must be 1 / must be 0 / no blocking value / conflict / not a side input | JUSTIFY (one hop) |
| SCOAP | log(1 + CC0, CC1, CO), regression | both, **long range** |

A *side input* of fault s is a node u outside the propagation cone FO(s) that
feeds a gate k inside it. To let the fault effect through k, u must hold k's
non-controlling value (1 for AND/NAND, 0 for OR/NOR). It is the off-path
condition the paper's Stage 02 section says the JUSTIFY relation should carry.

**Predictions, written before the run.** A drive-only encoder's embedding of
a node depends only on its ancestors (proved by the tests), and reverse level
and side-input class are functions of the node's descendants. So drive-only
**must** fail rev level and side inputs, and justify-only **must** fail fwd
level. SCOAP spans the whole circuit (51 levels on c432), so with 6 layers no
variant should fit it on unseen circuits.

**Held-out circuits**, mean ± std over 3 seeds (`results/hgat_probe.md` also has
the training-circuit fit):

| variant | fwd level bal. acc | rev level bal. acc | side bal. acc | side recall | side false + | R2 CC0 | R2 CC1 | R2 CO |
|---|---|---|---|---|---|---|---|---|
| majority class | 0.143 | 0.143 | 0.250 | 0.000 | 0.000 | -0.043 | -0.052 | -0.203 |
| hgat | 0.911 ± 0.027 | 0.960 ± 0.016 | 0.749 ± 0.002 | 0.784 ± 0.005 | 0.000 ± 0.000 | 0.456 ± 0.069 | 0.411 ± 0.041 | -0.048 ± 0.157 |
| drive-only | 0.867 ± 0.042 | 0.238 ± 0.011 | 0.317 ± 0.027 | 0.157 ± 0.063 | 0.043 ± 0.003 | 0.463 ± 0.210 | 0.478 ± 0.088 | -0.560 ± 0.348 |
| justify-only | 0.243 ± 0.007 | 0.948 ± 0.010 | 0.671 ± 0.010 | 0.686 ± 0.141 | 0.007 ± 0.005 | -0.283 ± 0.234 | -0.780 ± 0.157 | -0.182 ± 0.084 |
| tied | 0.828 ± 0.030 | 0.951 ± 0.027 | 0.775 ± 0.026 | 0.809 ± 0.057 | 0.008 ± 0.010 | 0.449 ± 0.063 | 0.410 ± 0.060 | 0.063 ± 0.077 |
| gat-undirected | 0.508 ± 0.028 | 0.687 ± 0.041 | 0.779 ± 0.075 | 0.781 ± 0.046 | 0.002 ± 0.002 | 0.349 ± 0.136 | 0.077 ± 0.122 | 0.037 ± 0.229 |
| mean-undirected | 0.436 ± 0.003 | 0.657 ± 0.014 | 0.786 ± 0.053 | 0.678 ± 0.111 | 0.034 ± 0.022 | 0.137 ± 0.025 | -0.121 ± 0.040 | -0.028 ± 0.140 |
| no-graph | 0.286 ± 0.000 | 0.292 ± 0.006 | 0.314 ± 0.003 | 0.140 ± 0.005 | 0.061 ± 0.001 | 0.163 ± 0.012 | -0.258 ± 0.034 | -0.219 ± 0.064 |
| hgat+edge | 0.911 ± 0.047 | 0.962 ± 0.006 | 0.761 ± 0.072 | 0.776 ± 0.152 | 0.000 ± 0.000 | 0.575 ± 0.030 | 0.440 ± 0.091 | 0.074 ± 0.221 |

Levels and side input are **balanced accuracy** (mean recall per class), so
always guessing one class scores 1 / (classes present), the *majority class*
row. *Side recall* is the exact-class recall on the 2,434 true side inputs and
is the number to read for that task. The balanced score averages over four
classes, one of which (*conflict*) has only 5 test nodes, so a single node
moves it by 0.05. *Side false +* is the fraction of the 162k non-side-inputs
flagged as one.

What it shows:

1. **Every theorem-backed prediction holds, by wide margins.** drive-only
   drops to the no-graph level on rev level (0.24 vs 0.29) and side inputs
   (side recall 0.16 vs 0.14). justify-only drops to it on fwd level (0.24 vs
   0.29). Each one-direction encoder keeps the task its own relation serves
   (drive-only fwd 0.87, justify-only rev 0.95).
2. **Direction-aware beats undirected on structure.** On held-out circuits,
   hgat reaches 0.91 / 0.96 on fwd / rev level. One attention relation over
   DRIVE u JUSTIFY (plain GAT) gets 0.51 / 0.69, and the mean aggregator (the
   GCN of the paper's Flaw 2) 0.44 / 0.66. The gaps to plain GAT (0.40 and
   0.27) are 14 and 7 times the larger seed standard deviation. Undirected
   models fit the training circuits almost as well
   (0.97 / 0.99) but generalise far worse.
3. **Separate parameters help a little.** tied (both relations, one shared
   `W` and `a`) matches hgat on rev level (0.95 vs 0.96) but trails on fwd
   level (0.83 vs 0.91, about 3 seed standard deviations). With 3 seeds this
   is suggestive, not settled.
4. **The fault-conditioned side-input task does not separate the
   architectures.** hgat, tied, plain GAT and hgat+edge all land at side
   recall 0.78–0.81, the mean aggregator at 0.68 ± 0.11. In hindsight this
   follows from the label: for a node outside FO(s), **any** neighbour inside
   FO(s) must be one of its readers (FO is closed under successors), and FO
   membership is an input feature. So an undirected model can find side inputs
   without knowing direction. The probe confirms the embeddings carry the
   off-path requirement (78% exact recall on unseen circuits, against 14%
   without the graph). It does **not** test the paper's sharper claim that
   anisotropy is what makes this possible. A probe that does needs the cone
   features removed, or a label that depends on direction beyond one hop.
5. **Long range does not transfer.** Every variant fits SCOAP on the training
   circuits (R² 0.96–0.97 for hgat) and loses most of it on unseen ones (CC0
   0.46, CC1 0.41, CO about 0). CO, the most global quantity (cost of
   observing a node at any output), is not predicted at all. This is §5
   again, measured with labels: 6 layers cannot compute a 51-level quantity,
   they can only memorise it per circuit.
6. **Edge features add little.** hgat+edge is within noise of hgat on levels
   and side inputs. CC0 improves (0.58 ± 0.03 vs 0.46 ± 0.07, outside the seed
   spread), CC1 and CO do not. Not enough to turn them on by default.

## 7. Open decisions this stage hands on

| question | evidence here | options |
|---|---|---|
| **How does the encoder see a whole fault cone?** | on the default flow, 4 layers see 2–38% of a fault's cone (c17 aside); SCOAP CO does not transfer at 6 layers | many more layers; weight-tied layers iterated to the cone radius (one parameter set, any depth); propagation in topological order (one sweep forward on DRIVE, one backward on JUSTIFY, the way DeepGate-style encoders work); the paper's cone truncation (slicing to FI(s) u FO(s) shrinks the graph but not its depth) |
| Does anisotropy matter for fault-specific conditions, not just structure? | the side-input probe cannot tell (§6, point 4) | rerun the probe without the cone features; add a multi-hop fault label |
| Keep `phi`? | not ablated yet | `type_dim=0` is one flag |
| Edge features on? | gain on CC0 only (§6, point 6) | leave off until a fault label needs the wire-level mark |

## 8. Run it

```bash
python -m pytest tests/test_hgat.py tests/test_probes.py -q   # 102 tests, ~75 s
python scripts/hgat_sweep.py              # 55 graphs, ~5 min       -> results/hgat_sweep.md
python scripts/hgat_mutants.py            # 18 mutants, ~10 min     -> results/hgat_mutants.md
python scripts/hgat_mutants.py --semantic # behavioural tests only  -> results/hgat_mutants_semantic.md
python scripts/hgat_probe.py --seeds 0 1 2   # 8 variants x 3 seeds, ~1 h CPU -> results/hgat_probe.md
```

Both long scripts take `--resume`, which keeps the rows already written (same
settings) and skips them. The probe was run that way, a few variants per call,
after a first background run was stopped by the machine running low on memory.
`hgat_probe.py --variants hgat drive-only --steps 300` gives a quick look.

## 9. Files

| path | what it is |
|---|---|
| `src/hgat.py` | `HGATLayer` (the equation), `HGATEncoder` (stack + residual + norm), `segment_softmax`, `unpack_heterodata` |
| `src/probes.py` | label oracles: `levels`, `scoap` (truth-table based, any cell type), `side_inputs`. Never features. |
| `tests/test_hgat.py` | the 86 encoder tests of §3 |
| `tests/test_probes.py` | the 16 oracle tests |
| `scripts/hgat_sweep.py` | §5 |
| `scripts/hgat_mutants.py` | §4 |
| `scripts/hgat_probe.py` | §6 |
| `results/hgat_*.md` | the tables (`.json` alongside has every number) |

## 10. Limits

* CPU only. A forward pass is 16–106 ms per graph, launch-bound rather than
  FLOP-bound, so a GPU will not help until graphs are batched.
* One probe flow (`techmap`) and one depth (6). The depth finding says the
  numbers will move with both.
* 3 seeds. Point 2 of §6 is far outside the seed spread. Point 3 is not.
* SCOAP uses the textbook per-branch convention (§ `scoap` docstring). A net
  feeding two pins of one gate is treated as two branches.

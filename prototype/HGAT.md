# Stage 3 — ENCODE: the relation-aware HGAT (and Stage 3.5: reach)

```
HeteroData(G, fault)  ->  HGATEncoder  ->  node embeddings [N, d]
   (Stage 2, unchanged)     src/hgat.py
```

This is the paper's Stage 02 (Encode), Stage 3 of the build plan. It turns the
fault-conditioned graph from Stage 2 into one embedding per node, and it
proves, before any policy sits on top, that those embeddings carry the circuit
and the fault. There is no PPO, no reinforcement learning, no adversary, no
vector generator, no Gumbel-Softmax, no reward and no RLHF here. §7 is
Stage 3.5: the same block shared across K steps, and how far it sees.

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
Neither covers a real fault cone. Stage 3.5 (§7) addresses that with one
shared block run K times, and recommends K = 32 with input injection.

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
Stage 3.5 added 12 more (30 in all, §7.2). The result files now list all 30.
The tables below are the Stage 3 eighteen.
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
in §8.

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

## 7. Stage 3.5: one shared block, run K times

Stage 3 ended on the depth wall (§5): a node's embedding can only depend on
nodes within K hops, K was 4, and a typical fault cone on the `techmap` flow
is 9 to 24 hops deep (81 on c6288). The Stage 3 probe could not even show the
problem, because it capped its level labels at 6. This stage asks whether
running the same HGAT block more times fixes it, measures what that costs, and
stops there. No PPO, RL, adversary, vector generator, Gumbel-Softmax, reward or
RLHF is added, and the Stage 2 graph is unchanged.

### 7.1 The shared-weight encoder

```python
enc = HGATEncoder.for_data(data, num_steps=16, shared_weights=True)
H = enc(data)                                   # one block, 16 steps
H = enc(data, num_steps=32)                     # the same weights, 32 steps
enc = HGATEncoder.for_data(data, num_steps=16, shared_weights=True,
                           input_injection=True)  # the mitigation of 7.5
```

```
H_0 = P x                                         P: bias-free Linear, 31 -> 64, no messages
H_k = LayerNorm( H_{k-1} + HGAT(H_{k-1}) )        k = 1 .. K, the SAME block every step
H_k = LayerNorm( H_{k-1} + HGAT(H_{k-1}) + H_0 )  with input_injection=True
```

The block is one Stage 3 `HGATLayer` (separate `W_r` and `a_r` for DRIVE and
JUSTIFY, `phi` in the logit, softmax per relation and target, sigma per
relation block), one skip and one LayerNorm. Nothing inside it changed. The
block maps width 64 to width 64, so the 31 Stage 2 features are first lifted
by `P`. `P` passes no messages, so the receptive field is still exactly K hops
(tested). Input injection adds the node's own `H_0` back at every step. It adds
no parameters and no hops (tested).

* **The parameter count does not depend on K.** 10,224 for every K (the
  Stage 3 stack of 4 layers has 32,832). `self.layers` holds one block, so
  `parameters()` never counts a shared weight twice.
* **K is a run-time argument** for a shared encoder (`num_steps=` in `encode`
  or `forward`). A stacked encoder refuses a K it was not built with.
* **Backward compatible.** `shared_weights=False` (the default) is the Stage 3
  stack. Its output, state_dict keys and parameter count are bit-identical to
  Stage 3, checked against a fingerprint of the old code.

### 7.2 What the tests check

`tests/test_hgat_shared.py` (46 tests), `tests/test_oversmoothing.py` (10),
`tests/test_cone_ablation.py` (5) and 9 new oracle tests in
`tests/test_probes.py`. Each claim is checked against something other than
the code under test.

| claim | test | checked against |
|---|---|---|
| K = 1 works, every K is the written-out loop | `test_one_step_works`, `test_every_k_is_the_hand_written_loop` (K = 2, 4, 9) | the loop `h = LN(h + layer(h))` written by hand from the encoder's parts |
| the default is still the Stage 3 stack | `test_k4_default_is_still_the_stage3_stack` | the Stage 3 state_dict keys, 32,832 parameters, the Stage 3 loop verbatim |
| a shared encoder IS a stack of copies of one block | `test_shared_k4_is_a_stack_of_four_copies_of_one_block` | a stacked encoder whose 4 layers hold the same weights: same output |
| shared weights are reused, not copied | `test_shared_parameters_are_reused_at_every_step` | the shared gradient equals the SUM of the unrolled stack's per-layer gradients (backpropagation through the repeated block) |
| parameters do not scale with K | `test_parameter_count_does_not_depend_on_k` (K = 1, 2, 4, 16, 32) | a closed-form count from the layer shapes |
| K sets the receptive field exactly | `test_k_sets_the_receptive_field_exactly` (K = 1, 2, 3, 5, 8, in float64 on c432) | BFS: the rows that change when one node's input changes ARE the K-hop ball |
| drive-only stays forward, justify-only backward, at every K | `test_one_relation_stays_one_directional_at_every_k` | the K-hop forward / backward ball by BFS |
| the full model combines both directions | `test_full_model_combines_both_directions` | its ball contains the forward and the backward ball, and for some sites is strictly larger (siblings: down one edge, up another) |
| one direction is still provably blind | `test_shared_one_direction_is_still_provably_blind` | the c17 node pairs of §3 (G1/G6, G10/G19), at K = 2 and 8 |
| DRIVE and JUSTIFY stay separate inside the block | `test_drive_and_justify_stay_separate_inside_the_block`, `test_editing_the_block_changes_every_step` | storage pointers; editing `a_drive` moves DRIVE attention at every step and leaves JUSTIFY's untouched |
| gradients reach all K steps and stop there | `test_gradient_flows_through_all_k_steps_and_no_further` | d(output of v) / d(input of u) is non-zero exactly on the K-hop ball of v (BFS), and every parameter gets a gradient |
| batching, edge order, no NaN/Inf | `test_a_batch_of_variable_size_graphs_is_its_graphs_side_by_side`, `test_edge_order_does_not_matter`, `test_no_nan_or_inf_at_k64` (inputs x1, x100) | graphs run one by one; shuffled edges; K = 64 |
| input injection is the equation, adds no parameters or hops | `test_input_injection_is_the_hand_written_loop`, `..._is_off_by_default_and_adds_no_parameters`, `..._needs_the_projection`, `..._keeps_the_receptive_field`, `test_injection_adds_the_input_not_the_state` | the written-out loop with `+ H_0`; the same weights with injection off; BFS; a silent block, where only a new term can move the output |
| the collapse metrics read collapse as collapse | `test_neighbour_averaging_is_detected_as_collapse` | a positive control: 400 steps of plain neighbour averaging on c432 must drive the varying fraction to ~0 and cosine to ~1 |
| the metrics are right | `test_pairwise_cosine_matches_brute_force`, closed-form cases | the O(N^2) cosine matrix; identical rows (full collapse), orthonormal rows (none) |
| the no-cone mask removes exactly two columns | `test_exactly_the_two_cone_columns_are_removed`, `test_without_cones_the_only_fault_information_is_the_site` | x(fault) - x(no fault) is non-zero only in the site's row, in the 3 fault columns |
| the probe runs the mask it claims | `test_the_probe_items_use_the_mask` | the probe script's own item builder |
| the new label oracles | `test_cone_labels_agree_with_fault_cone_and_networkx`, `test_side_input_hops_mark_exactly_the_side_inputs`, c17 by hand | the Stage 2 `fault_cone`, networkx shortest paths, hand-worked c17 |

The Stage 3 configs (default, 2 and 6 layers, 3 heads, edge features, tied,
bare equation, drive-only, justify-only) were also fingerprinted before the
refactor and after it: output, attention, state_dict keys and parameter count
are bit-identical.

**Mutation check.** `scripts/hgat_mutants.py` now plants 30 one-line bugs:
the 18 of §4 plus 12 for this stage, across `src/hgat.py`,
`src/oversmoothing.py`, `src/probes.py` and the probe script. They are: the
block re-created at every step, a run-time K that is silently ignored, H_0
re-added when nobody asked, `return_hidden` recording the message not the
state, only the last step's attention kept, injection ignored, injection of
H_{k-1} in place of H_0, a cosine that counts each node against itself,
variance taken over features not nodes, two hop oracles off by one hop, and
the cone mask not applied. **Full suite: 30 / 30 killed. Behavioural tests
only: 29 / 30 on the first run.** The survivor, `injection-of-previous-state`,
adds H_{k-1} instead of H_0. LayerNorm does not change when its input is
scaled, LN(2h) = LN(h), so adding the state to itself is almost no change at
all, and no behavioural test said what has to be injected.
`test_injection_adds_the_input_not_the_state` now does: with every message
zeroed and a non-trivial LayerNorm, injecting H_0 must still move the
output. After it, **30 / 30**. Results: `results/hgat_mutants.md`,
`results/hgat_mutants_semantic.md`.

### 7.3 The probe

`scripts/hgat_depth_probe.py`. Same circuits, split, flow and (circuit, fault)
items as the Stage 3 probe (§6): train c17, c432, c499, c880, c1355, c1908, test
c2670, c3540, c5315, c6288, c7552, 24 / 12 faults per circuit from the same
random generator. Encoder plus one linear head per task, hidden 32, 1,500 Adam
steps, 3 seeds. What changed is the labels. Stage 3 capped levels at 6, which
hid the depth wall. Here every label also carries **the number of hops the
information has to travel**, so recall can be read by distance band, and a
band that starts beyond K is out of reach whatever the model learned.

| task | label | hops it needs |
|---|---|---|
| input depth | longest path from a PI, 12 bins (0, 1, 2, 3, 4-5, 6-7, 8-11, 12-15, 16-23, 24-31, 32-47, 48+) | the level itself |
| output distance | longest path to a PO, same bins | the reverse level |
| side input | the Stage 3 label (must be 1 / must be 0 / ...) | d_FO(reader) + 1: out from the site to the reader, back one JUSTIFY hop |
| cone class | outside / fan-in cone FI(s) / fan-out cone FO(s) / site | hop distance from the site |
| SCOAP | log(1 + CC0, CC1, CO), regression | whole circuit |

Two experiments. **depth**: the Stage 3 items (stem and branch faults), cone
features on. **cones**: stem faults only, cone features on and off (7.6).
Distance bands are 0-3, 4-7, 8-15, 16-31, 32-47, 48+. Chance on a 12-class
balanced accuracy is 0.083. Full tables, every band, every circuit:
`results/hgat_depth_depth.md` and `results/hgat_depth_cones.md`.

### 7.4 Result: K buys reach, and plain sharing pays for it with local detail

Held-out circuits, cone features on, mean ± std over 3 seeds. *Collapse
indicator* is the varying fraction of H_K: the share of embedding energy that
differs between nodes (1 = all different, 0 = every node the same vector).
*Self-readout* is cone-class balanced accuracy. With the cone features on, a
node's cone class is written in its own input row, so this number falls only
if the encoder has lost its own input. Runtime is the bare encoder on c6288
(4,496 nodes), CPU, see 7.8.

| Model | K | Params | Runtime fwd / fwd+bwd ms | Output distance | Input depth | Side input | Collapse indicator | Self-readout |
|---|---|---|---|---|---|---|---|---|
| Stage 3 stack (baseline) | 4 | 32,832 | 20 / 50 | 0.447 ± 0.005 | 0.380 ± 0.019 | 0.741 ± 0.152 | 0.70 | 0.981 |
| shared | 4 | 10,224 | 16 / 49 | 0.442 ± 0.006 | 0.378 ± 0.011 | 0.743 ± 0.038 | 0.65 | 0.964 |
| shared | 8 | 10,224 | 32 / 98 | 0.530 ± 0.013 | 0.473 ± 0.023 | 0.588 ± 0.064 | 0.66 | 0.918 |
| shared | 16 | 10,224 | 64 / 202 | 0.582 ± 0.011 | 0.541 ± 0.050 | 0.308 ± 0.018 | 0.63 | 0.886 |
| shared | 32 | 10,224 | 131 / 390 | 0.608 ± 0.019 | 0.639 ± 0.016 | 0.194 ± 0.114 | 0.59 | 0.736 |
| shared + injection | 4 | 10,224 | ≈ 16 / 49 * | 0.441 ± 0.013 | 0.376 ± 0.021 | 0.768 ± 0.052 | 0.63 | 0.985 |
| shared + injection | 8 | 10,224 | ≈ 32 / 98 * | 0.527 ± 0.005 | 0.461 ± 0.011 | 0.704 ± 0.050 | 0.65 | 0.966 |
| shared + injection | 16 | 10,224 | 67 / 198 | 0.604 ± 0.006 | 0.555 ± 0.012 | 0.657 ± 0.011 | 0.69 | 0.994 |
| shared + injection | 32 | 10,224 | 134 / 397 | 0.644 ± 0.043 | 0.555 ± 0.029 | 0.722 ± 0.014 | 0.68 | 0.992 |
| shared + injection | 64 | 10,224 | 267 / 788 | 0.662 ± 0.032 | 0.595 ± 0.029 | 0.746 ± 0.094 | 0.71 | 0.992 |

\* not timed separately. At K = 16, 32 and 64 injection costs within 5% of plain sharing (7.8).

Recall by band, held out (input depth / output distance):

| model | K | 0-3 | 4-7 | 8-15 | 16-31 | 32-47 | 48+ |
|---|---|---|---|---|---|---|---|
| Stage 3 stack | 4 | 0.90 / 0.97 | 0.18 / 0.43 | 0.25 / 0.15 | 0.09 / 0.11 | 0.04 / 0.17 | 0.01 / 0.01 |
| shared | 16 | 0.95 / 0.95 | 0.74 / 0.83 | 0.31 / 0.41 | 0.29 / 0.25 | 0.10 / 0.17 | 0.01 / 0.00 |
| shared | 32 | 0.95 / 0.92 | 0.84 / 0.84 | 0.64 / 0.49 | 0.44 / 0.18 | 0.10 / 0.57 | 0.01 / 0.02 |
| shared + injection | 16 | 0.95 / 0.99 | 0.74 / 0.90 | 0.38 / 0.41 | 0.30 / 0.20 | 0.12 / 0.18 | 0.02 / 0.01 |
| shared + injection | 32 | 0.92 / 0.99 | 0.62 / 0.87 | 0.48 / 0.53 | 0.37 / 0.32 | 0.13 / 0.32 | 0.03 / 0.01 |
| shared + injection | 64 | 0.94 / 0.99 | 0.74 / 0.83 | 0.54 / 0.56 | 0.37 / 0.30 | 0.15 / 0.56 | 0.02 / 0.00 |

What it shows:

1. **Sharing costs nothing at equal K.** Shared K = 4 matches the Stage 3
   stack on both depth labels (0.378 vs 0.380, 0.442 vs 0.447) with a third of
   the parameters. Its side recall is the same on average and far steadier
   across seeds (± 0.04 against ± 0.15).
2. **More steps buy reach.** At K = 4 the 4-7 band is near the floor (0.18
   input depth): it starts at the edge of what 4 hops can see. From K = 8 on,
   that band reaches 0.5-0.9. Over all bands, input depth goes from 0.38 to
   0.55-0.64 and output distance from 0.45 to 0.58-0.66.
3. **Reach is not the same as use.** Every band inside the receptive field is
   still only partly learned. At K = 32 the 16-31 band scores 0.18-0.44, and
   at K = 64 the 32-47 band 0.15 / 0.56. The model can see that far but has
   not learned to count that far from these 6 training circuits. The
   training fit on input depth is 0.91-0.97, so this is a generalisation gap,
   not a capacity limit.
4. **Plain sharing loses local detail as K grows.** Side recall falls from
   0.74 (K = 4) to 0.31 (K = 16) and 0.19 (K = 32). Self-readout falls from
   0.96 to 0.74. A cone class that is literally in the node's own input row is
   misread a quarter of the time at K = 32. At K = 32 this already shows on the
   training circuits (self-readout 0.81, side recall 0.81), so it is an
   optimisation failure, not only a transfer one.
5. **Input injection removes that cost and keeps most of the reach.** With
   H_0 added back at every step, side recall stays at 0.66-0.77 and
   self-readout at 0.97-0.99 for every K up to 64. The depth labels match
   plain sharing within noise at K ≤ 16, and output distance keeps rising at
   32 and 64 (0.64, 0.66). The one thing it gives up is input depth at K = 32
   (0.56 against 0.64 for plain sharing). This is the configuration to carry
   forward.

### 7.5 Oversmoothing: the nodes do not merge, but the input fades

`src/oversmoothing.py`, on one graph per test circuit, at every step:

| model | K | varying fraction untrained H_K | trained H_1 | trained H_K | mean pairwise cos H_K | effective rank H_K (of 64) | cos(H_K, H_{K-1}) |
|---|---|---|---|---|---|---|---|
| Stage 3 stack | 4 | 0.36 | 0.66 | 0.70 | 0.30 | 40.7 | 0.63 |
| shared | 4 | 0.35 | 0.63 | 0.65 | 0.35 | 33.8 | 0.90 |
| shared | 16 | 0.52 | 0.52 | 0.63 | 0.37 | 34.1 | 0.97 |
| shared | 32 | 0.63 | 0.45 | 0.59 | 0.41 | 29.9 | 0.98 |
| shared + injection | 16 | 0.50 | 0.59 | 0.69 | 0.31 | 36.4 | 0.98 |
| shared + injection | 32 | 0.56 | 0.56 | 0.68 | 0.32 | 35.2 | 0.996 |
| shared + injection | 64 | 0.62 | 0.52 | 0.71 | 0.29 | 36.2 | 0.997 |

**Classic oversmoothing does not appear.** Classic oversmoothing means
every node converging to the same vector. Here, at every K, about 60-70% of
the embedding energy still differs between nodes, mean pairwise cosine stays
at 0.29-0.41, and the effective rank at 30-41 of 64. Untrained deeper
encoders are *more* varied, not less. The metrics are not blind: the test
suite's positive control (400 steps of plain neighbour averaging on c432)
drives the varying fraction to about 0 and the cosine to about 1. What
prevents the merge here is the residual path and LayerNorm, which plain
averaging does not have.

**What does appear is a weaker, local version, and the global metrics miss
it.** With plain sharing, H_K is the sum of K messages piled on H_0, and the
node's own input becomes a smaller and smaller share of it. That is the fall
in self-readout and side recall of 7.4, while the varying fraction barely
moves (0.65 to 0.59). So the useful collapse indicator for this encoder is
self-readout, not variance.

**The simplest mitigation, input injection, fixes it.** It adds H_0 at every
step, with no new parameters and no new hops. It also makes the recurrence
settle (consecutive steps 0.996 similar at K = 32), and that makes the
encoder safe to run longer than it was trained for. Same weights, run for
2K steps:

| model | K -> 2K | input depth | output distance | side recall | self-readout |
|---|---|---|---|---|---|
| shared | 16 -> 32 | 0.54 -> 0.25 | 0.58 -> 0.30 | 0.31 -> 0.11 | 0.89 -> 0.42 |
| shared | 32 -> 64 | 0.64 -> 0.53 | 0.61 -> 0.49 | 0.19 -> 0.09 | 0.74 -> 0.21 |
| shared + injection | 16 -> 32 | 0.555 -> 0.49 | 0.60 -> 0.49 | 0.66 -> 0.53 | 0.99 -> 0.97 |
| shared + injection | 32 -> 64 | 0.555 -> 0.53 | 0.64 -> 0.62 | 0.72 -> 0.70 | 0.99 -> 1.00 |
| shared + injection | 64 -> 128 | 0.60 -> 0.60 | 0.66 -> 0.65 | 0.75 -> 0.71 | 0.99 -> 1.00 |

A plain shared encoder falls apart past its trained K. An injected one at
K ≥ 32 barely notices. Running it longer also does not *add* anything: the
extra steps converge instead of reaching further. So K is still a training
decision, not a free knob at inference.

### 7.6 Without the cone flags

With the cone flags on, "is this node in the fault's cone?" can be read off the
input. The ablation drops exactly those two columns (`in_fanin_cone`,
`in_fanout_cone`, via Stage 2's own `IndicatorFaultEncoder(include_cones=False)`)
and keeps everything else. **What the model still gets:**

* the 26 structural features, unchanged: gate-type one-hot, PI / PO flags,
  log fan-in and fan-out
* the fault's three bits (`fault_present`, `sa0`, `sa1`), on the site's row
  only. Tested: x(fault) - x(no fault) is non-zero in that one row and those
  three columns, and nowhere else.
* the graph, unchanged: the same DRIVE and JUSTIFY edges

So any knowledge of the cone now has to be computed: the site's bit has to
travel there by message passing. Stem faults only. Without cones, and with
edge features off, a branch fault has the same x as the stem fault at the same
driver (tested), so the fault itself would be ambiguous.

**Predictions.** FO(s) is the set of descendants of s, and a node hears its
ancestors only through DRIVE. So justify-only can never find FO, drive-only
can never find FI, and a side input (outside FO, reading into FO) needs both
relations. An undirected model sees the site but not which way the path runs.
**A K-step encoder also cannot find cone nodes more than K hops from the site.**
Counted on the 60 test faults, that caps cone balanced accuracy (outside and
site counted as perfect) at 0.724 for K = 16 and 0.833 for K = 32. At K = 16,
64% of fan-in-cone nodes and 26% of fan-out-cone nodes are within reach; at
K = 32, 86% and 48%. c6288's large cones dominate the counts.

Held-out circuits, stem faults, mean ± std over 3 seeds (`results/hgat_depth_cones.md`):

| model | K | cones | output distance | input depth | side recall | cone bal. | FO recall | FI recall | train cone bal. |
|---|---|---|---|---|---|---|---|---|---|
| shared | 16 | on | 0.58 ± 0.04 | 0.51 ± 0.05 | 0.36 ± 0.15 | 0.91 ± 0.05 | 0.99 | 0.88 | 0.98 |
| shared + injection | 16 | on | 0.61 ± 0.01 | 0.53 ± 0.07 | 0.57 ± 0.14 | 1.00 ± 0.00 | 1.00 | 0.99 | 1.00 |
| shared + injection | 32 | on | 0.63 ± 0.03 | 0.60 ± 0.05 | 0.59 ± 0.12 | 0.99 ± 0.01 | 1.00 | 0.99 | 1.00 |
| Stage 3 stack | 4 | off | 0.43 ± 0.01 | 0.38 ± 0.01 | 0.16 ± 0.01 | 0.51 ± 0.01 | 0.08 | 0.06 | 0.75 |
| shared | 4 | off | 0.42 ± 0.01 | 0.36 ± 0.02 | 0.25 ± 0.13 | 0.49 ± 0.01 | 0.09 | 0.02 | 0.73 |
| shared | 16 | off | 0.60 ± 0.02 | 0.52 ± 0.05 | 0.10 ± 0.03 | 0.42 ± 0.02 | 0.10 | 0.05 | 0.72 |
| shared | 32 | off | 0.58 ± 0.02 | 0.60 ± 0.02 | 0.22 ± 0.27 | 0.34 ± 0.07 | 0.40 | 0.24 | 0.50 |
| shared + injection | 16 | off | 0.62 ± 0.01 | 0.52 ± 0.03 | 0.15 ± 0.03 | 0.51 ± 0.00 | 0.09 | 0.05 | 0.74 |
| shared + injection | 32 | off | 0.61 ± 0.03 | 0.54 ± 0.01 | 0.18 ± 0.02 | 0.52 ± 0.01 | 0.10 | 0.14 | 0.74 |
| drive-only | 16 | off | 0.09 ± 0.01 | 0.58 ± 0.05 | 0.14 ± 0.15 | 0.32 ± 0.05 | 0.39 | 0.11 | 0.46 |
| justify-only | 16 | off | 0.65 ± 0.03 | 0.09 ± 0.02 | 0.01 ± 0.02 | 0.28 ± 0.01 | 0.21 | 0.27 | 0.43 |
| gat-undirected | 16 | off | 0.30 ± 0.02 | 0.21 ± 0.06 | 0.12 ± 0.20 | 0.41 ± 0.14 | 0.53 | 0.03 | 0.56 |
| shared + injection, 2x width, 4x steps | 16 | on | 0.58 ± 0.03 | 0.52 ± 0.06 | 0.68 ± 0.02 | 1.00 ± 0.00 | 1.00 | 1.00 | 1.00 |
| shared + injection, 2x width, 4x steps | 16 | off | 0.62 ± 0.01 | 0.53 ± 0.05 | 0.31 ± 0.03 | **0.70 ± 0.01** | 0.29 | 0.59 | 0.97 |
| shared + injection, 2x width, 4x steps | 32 | off | 0.68 ± 0.02 | 0.58 ± 0.01 | 0.41 ± 0.08 | **0.75 ± 0.03** | 0.34 | 0.79 | 1.00 |
| drive-only, 2x width, 4x steps | 16 | off | 0.09 ± 0.01 | 0.53 ± 0.03 | 0.22 ± 0.14 | 0.31 ± 0.09 | 0.37 | 0.08 | 0.56 |
| justify-only, 2x width, 4x steps | 16 | off | 0.64 ± 0.01 | 0.07 ± 0.01 | 0.03 ± 0.01 | 0.30 ± 0.01 | 0.19 | 0.35 | 0.46 |
| gat-undirected, 2x width, 4x steps | 16 | off | 0.29 ± 0.07 | 0.21 ± 0.02 | 0.04 ± 0.03 | 0.37 ± 0.09 | 0.32 | 0.01 | 0.69 |

The last six rows are hidden 64 and 6,000 steps (`results/hgat_depth_cones_long.md`).

What it shows:

1. **Structure does not need the cone flags.** Input depth and output
   distance are the same with and without them (K = 16: 0.52 / 0.60 off,
   0.51 / 0.58 on). The direction results of Stage 3 hold without them too,
   at K = 16: drive-only is blind to output distance (0.09), justify-only to
   input depth (0.09), and the undirected GAT is poor on both (0.21 / 0.30)
   while the two-relation encoder gets 0.52 / 0.60.
2. **At the probe's standard budget (hidden 32, 1,500 steps) nothing finds
   the cone.** Every variant scores at or below 0.51 on cone class, which is
   what you get by calling every node "outside" and finding the marked site.
   FO recall is at most 0.10 for the two-relation encoder at K ≤ 16. The
   training circuits are not fitted either (0.72-0.76). Because the full model
   also fails, the direction predictions cannot be checked at this budget. The
   one-direction models' FO / FI "recall" of 0.1-0.5 comes with false
   positives everywhere (their cone balanced accuracy, 0.28-0.32, is below the
   all-outside score), so it is guessing from structure, not detection.
3. **With a bigger budget it does find the cone, up to its reach.**
   At hidden 64 and 6,000 steps (the last six rows) the
   two-relation encoder fits the training circuits (0.97 at K = 16, 1.00 at
   K = 32) and transfers. At K = 16 it scores 0.70 against the 0.724 ceiling,
   at K = 32 0.75 against 0.833. By hop band, the cut-off is the receptive
   field itself:

   | model, no cone flags, 2x width, 4x steps | 0-3 | 4-7 | 8-15 | 16-31 | 32-47 | 48+ |
   |---|---|---|---|---|---|---|
   | shared + injection, K = 16 | 0.93 | 0.96 | 0.96 | 0.08 | 0.05 | 0.07 |
   | shared + injection, K = 32 | 0.95 | 0.95 | 0.92 | 0.61 | 0.10 | 0.03 |
   | drive-only, K = 16 | 0.19 | 0.19 | 0.24 | 0.24 | 0.24 | 0.30 |
   | justify-only, K = 16 | 0.19 | 0.23 | 0.34 | 0.24 | 0.20 | 0.23 |
   | gat-undirected, K = 16 | 0.21 | 0.18 | 0.17 | 0.18 | 0.18 | 0.26 |

   Side inputs follow: 0.55-0.68 recall within 15 hops at K = 16, against
   0.70-0.77 with the flags at the same budget. So the site's own bit plus the
   graph is enough to compute the cone on circuits never seen, out to K hops.
   What the cone flags add is the cone beyond K, for free.
4. **Only the two directed relations together find it.** drive-only,
   justify-only and the undirected GAT (one attention relation over both edge
   sets) stay at 0.30-0.37 under the same budget and K. Their band recall is
   flat at about 0.2 from the nearest band to the farthest, so they are
   guessing from structure, with no distance cut-off. They also do not fit
   the training circuits (0.46-0.69, against 0.97). This is the sharper test
   Stage 3 could not run (§6, point 4). For a fault-specific condition that
   has to travel, the anisotropic two-relation encoder works and the
   undirected one does not. Two caveats. The one-relation variants have about
   half the parameters. And one prediction is **not** confirmed: drive-only
   can in principle hear the site from every descendant within K hops, yet it
   does not learn the fan-out cone either, not even on the training circuits.
   Why was not tested.

### 7.7 c6288 is still out of reach

c6288 (the 16 x 16 multiplier) is 240 levels deep under `techmap`, and its
fault cones are wide. For the 12 test faults of the depth probe, 64% of the
cone nodes are 32 or more hops from the site and 38% are 48 or more. 70% of
its 4,496 nodes have input depth 48 or more, and 62% have 64 or more.

* **On its shallow classes it improves like every other circuit.** c6288
  balanced accuracy (input depth / output distance) goes from 0.35 / 0.51 for
  the Stage 3 stack to 0.56 / 0.55 with injection at K = 16 and 0.63 / 0.57 at
  K = 64.
* **On its deep part nothing works, at any K tested.** Recall in the 48+ band
  is 0.00-0.03 for every model, K = 64 included. A model with K < 48 cannot see
  that far. At K = 64 the cause is the training set: only 44 training-circuit
  nodes (c432, c1908) have input depth 48 or more, and none has 64 or more. So
  the head never learns that class, and 62% of c6288's nodes are 64 or more
  levels deep, more than a 64-step encoder can count anyway.
* The per-circuit score hides this, because "48+" is one class of twelve.

So c6288 stays inadequate. Fixing it needs either a training set with
circuits that deep or an encoder whose reach does not grow one hop per step.
This stage does neither (see 8).

### 7.8 Cost, and the choice of K

`scripts/hgat_runtime.py`: the bare encoder, untrained, one process, median of
15 calls, on an otherwise idle Kaggle machine (4 vCPU, T4). Full table:
`results/hgat_runtime_cpu.md` and `results/hgat_runtime_t4.md`.

| config | K | params | CPU c432 fwd | CPU c6288 fwd / fwd+bwd | T4 c6288 fwd / fwd+bwd |
|---|---|---|---|---|---|
| Stage 3 stack | 4 | 32,832 | 5.7 | 20.1 / 50.4 | 5.5 / 17.7 |
| shared | 4 | 10,224 | 5.8 | 15.5 / 49.3 | 5.6 / 17.9 |
| shared | 8 | 10,224 | 11.3 | 31.5 / 97.9 | 10.8 / 35.6 |
| shared | 16 | 10,224 | 23.5 | 63.9 / 202.0 | 21.7 / 69.1 |
| shared | 32 | 10,224 | 45.8 | 130.6 / 390.0 | 43.8 / 139.4 |
| shared + injection | 16 | 10,224 | 24.7 | 66.7 / 197.9 | 22.5 / 71.6 |
| shared + injection | 32 | 10,224 | 48.3 | 134.0 / 396.8 | 44.0 / 140.4 |
| shared + injection | 64 | 10,224 | 94.8 | 266.5 / 787.6 | 89.3 / 282.1 |

(milliseconds; CPU = 4 threads.)

Cost is linear in K on both devices. On the CPU, one step costs about
4 ms forward on c6288. On the T4 it costs about 1.4 ms at any graph size,
because a T4 is launch-bound here (c432 and c6288 cost the same). Injection is
free. Sharing does not make a step cheaper, it only stops the parameter count
growing. Encoding one c6288 state at K = 32 takes 0.13 s on this CPU and
0.044 s on a T4.

**The smallest useful K is 16, with input injection.** It is the smallest K
at which:

* input depth is flat from 16 to 32 (0.555 at both) and gains only 0.04 at 64
* output distance has made most of its gain (0.45 at K = 4, 0.60 at 16,
  0.64 at 32, 0.66 at 64)
* local information is intact (side recall 0.66, self-readout 0.99)
* without cone flags, at the larger budget, cone membership is recovered out to its 16-hop reach

Below 16, the 8-15 band is out of reach and both depth labels are 0.08-0.09
lower. **K = 32 is the better default for what comes next.** On the four test
circuits other than c6288, K = 16 leaves 3-38% of fault-cone nodes 16 or more
hops from the site, and K = 32 leaves about 2% at most. It is also stable when run
past its training K (7.5), and costs about twice K = 16. Going past 32 buys
little on these circuits (K = 64: +0.02 to +0.04 on the depth labels, within
about one seed standard deviation), and does not fix c6288.

### 7.9 What this stage settles, and what it does not

* **Settled.** Sharing one block across K steps costs nothing at K = 4 and
  removes the parameter cost of depth (10,224 parameters for every K). The
  receptive field is exactly K hops, tested by BFS for the full model and both
  one-relation models. Every Stage 3 config is bit-identical.
* **Settled.** More steps buy reach. Depth labels improve from K = 4 to 16
  and more slowly after.
* **Settled.** Plain sharing at K ≥ 16 loses the node's own input (7.4, 7.5).
  The global oversmoothing metrics do not show it. Input injection removes it
  for free, and also makes the iteration converge.
* **Settled, with a budget caveat.** The fault's cone can be computed from the
  site's own bit, without cone flags, on unseen circuits, out to K hops. At
  the probe's standard budget it is not learned at all. At 2x width and 4x
  steps it is.
* **Settled for this probe.** Computing a fault-specific condition that has
  to travel needs the two directed relations: without the cone flags,
  drive-only, justify-only and the undirected GAT all fail where the
  two-relation encoder succeeds (7.6).
* **Not settled.** Labels inside the receptive field but far from the node
  (16-47 hops) are only partly learned (0.15-0.56). Seeing is not counting.
* **Not settled.** c6288, and anything else deeper than the training circuits.
* **Not shown.** That this encoder is good enough for a policy. The probes test
  what the embeddings carry, not whether PPO can use them.

## 8. Open decisions this stage hands on

| question | evidence here | options |
|---|---|---|
| **Freeze the encoder for Stage 4?** | shared + injection at K = 32 carries depth, side inputs and (with enough training) the fault's cone out to 32 hops, stably (§7) | freeze the design (shared block, injection, K = 32, cone flags on), keep training the weights with the policy; or first try the topological-order encoder below |
| How does the encoder reach past 32-64 hops (c6288, deep cones)? | K = 64 still scores 0 on the 48+ band; 62% of c6288's nodes are 64 or more levels deep; no training circuit is deeper than 54 (§7.7) | propagation in topological order (one DRIVE sweep forward, one JUSTIFY sweep back, any depth in one pass, the way DeepGate-style encoders work); deeper training circuits; the paper's cone truncation (shrinks the graph, not its depth) |
| Keep the cone flags as input? | without them the cone is learned only with 2x width and 4x steps, and only out to K hops (§7.6); with them it is exact at any distance | keep them (they are exact and cheap, from Stage 2); the no-cone result says the encoder could replace them inside its reach, not beyond |
| Does anisotropy matter for fault-specific conditions? | without the cone flags, at 2x width and 4x steps, only the two-relation encoder recovers the cone (0.70 against 0.30-0.37 for drive-only, justify-only and undirected, §7.6); with the flags the task is local and does not separate them | settled for this probe; caveat: the one-relation variants have about half the parameters |
| Keep `phi`? | not ablated yet | `type_dim=0` is one flag |
| Edge features on? | gain on CC0 only (§6, point 6) | leave off until a fault label needs the wire-level mark |

## 9. Run it

```bash
python -m pytest tests -q                 # 846 tests, ~1 min (172 for Stage 3 / 3.5)
python scripts/hgat_sweep.py              # 55 graphs, ~5 min       -> results/hgat_sweep.md
python scripts/hgat_mutants.py            # 30 mutants, ~10 min     -> results/hgat_mutants.md
python scripts/hgat_mutants.py --semantic # behavioural tests only  -> results/hgat_mutants_semantic.md
python scripts/hgat_probe.py --seeds 0 1 2   # Stage 3 probe, 8 variants x 3 seeds, ~1 h CPU -> results/hgat_probe.md
# Stage 3.5 probes (each run takes --device cuda:0 too; results are not bit-identical across devices)
python scripts/hgat_depth_probe.py --experiment depth --seeds 0 1 2    # -> results/hgat_depth_depth.md
python scripts/hgat_depth_probe.py --experiment cones --seeds 0 1 2    # -> results/hgat_depth_cones.md
python scripts/hgat_depth_probe.py --experiment depth --runs hgat:inject:16:on hgat:inject:32:on --seeds 0 1 2
python scripts/hgat_depth_probe.py --experiment cones --hidden 64 --steps 6000 \
    --runs hgat:inject:16:off --seeds 0 1 2 --out results/hgat_depth_cones_long
python scripts/hgat_runtime.py --device cpu --out results/hgat_runtime_cpu   # and --device cuda:0
```

The probe scripts take `--resume` (keep the rows already written, same
settings, skip them) and `--merge part1.json part2.json ...` (combine part
files written by separate processes; settings must match and no
(run, seed) may repeat). The Stage 3.5 results were produced that way: part
on this laptop (CPU), part on a Kaggle machine (4 vCPU, 2 x T4), after the
Kaggle copy was shown to build the identical 144 / 60 probe items (same Yosys
build, matching hash of every label count and fault). Each row records its
device. Three seed-0 runs done on both agree to within seed noise (e.g.
injection K = 16 without cones: 0.498 / 0.633 / 0.142 on CPU and
0.498 / 0.632 / 0.142 on a T4 for input depth / output distance / side recall).

## 10. Files

| path | what it is |
|---|---|
| `src/hgat.py` | `HGATLayer` (the equation), `HGATEncoder` (stacked or shared, residual + norm, optional input injection), `segment_softmax`, `unpack_heterodata` |
| `src/probes.py` | label oracles: `levels`, `scoap` (truth-table based, any cell type), `side_inputs`, `cone_labels`, `fo_hops`, `side_input_hops`. Never features. |
| `src/oversmoothing.py` | collapse diagnostics: pairwise cosine, variance, varying fraction, effective rank, step similarity |
| `tests/test_hgat.py` | the 86 encoder tests of §3 |
| `tests/test_hgat_shared.py` | the 46 shared-encoder tests of §7.2 |
| `tests/test_oversmoothing.py`, `tests/test_cone_ablation.py` | 10 diagnostics tests, 5 ablation-mask tests |
| `tests/test_probes.py` | the 25 oracle tests |
| `scripts/hgat_sweep.py` | §5 |
| `scripts/hgat_mutants.py` | §4, §7.2 |
| `scripts/hgat_probe.py` | §6 |
| `scripts/hgat_depth_probe.py` | §7.3-7.7 |
| `scripts/hgat_runtime.py` | §7.8 |
| `results/hgat_*.md` | the tables (`.json` alongside has every number) |

## 11. Limits

* Timings are launch-bound, not FLOP-bound. On the probe's training graphs
  (at most 993 nodes) a T4 training step was no faster than two CPU threads;
  on c6288 the bare encoder is about 3x faster on the T4 (7.8). Batching many
  graphs (Stage 4 rollouts) is where a GPU should start to pay.
* One flow (`techmap`), one hidden size for the main probes (32), 6 training
  circuits, 3 seeds. Side recall in particular moves a lot between seeds
  (the Stage 3 stack: ± 0.15).
* The no-cone budget check changed two things at once (hidden 32 -> 64,
  1,500 -> 6,000 steps), so it does not say which of them mattered.
* The probes measure what a linear head can read from the embeddings. They
  do not show that a policy can use them.
* SCOAP CO moves by ± 0.2-0.5 R² between seeds at every K, so no CO claim is
  made here.
* SCOAP uses the textbook per-branch convention (§ `scoap` docstring). A net
  feeding two pins of one gate is treated as two branches.

# HGAT mutation check: full test file

Each mutant is a one-line edit to a copy of `src/hgat.py`; `tests/test_hgat.py` must fail on it.

**18 / 18 killed.**

| mutant | what it breaks | killed | first failing test |
|---|---|---|---|
| `shared-W` | JUSTIFY reuses DRIVE's projection: one W for both directions | yes | `test_relations_own_separate_parameters` |
| `one-adjacency` | every relation reads the DRIVE edge set: direction collapsed | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `undirected` | each relation sees the union of both edge sets | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `reversed-messages` | messages flow target -> source: DRIVE hears the fan-out | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `global-softmax` | attention normalised over all edges of the relation, not per target | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `source-softmax` | attention normalised over the edges leaving a node, not entering it | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `self-message` | the message is the target's own state W_r h_i, not the neighbour's | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `no-phi` | the gate-type pair term is dropped from the logit | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `phi-unordered` | phi indexes the pair (t_j, t_i): NAND-reads-PI == PI-read-by-NAND swapped | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `a-layout` | a_r sliced in the wrong order: target and neighbour halves swapped | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `no-leaky` | LeakyReLU removed from the attention logit | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `unstable-softmax` | the max shift removed: exp() of a raw logit | yes | `test_segment_softmax_sums_to_one_and_survives_huge_logits` |
| `sum-relations` | relations summed into one block instead of concatenated | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `no-activation` | sigma dropped: each relation block is linear in its messages | yes | `test_layer_is_the_equation[None-1-8-0-elu]` |
| `edge-logit-only` | edge features enter the logit but not the message | yes | `test_layer_is_the_equation[None-2-8-2-tanh]` |
| `dropout-in-eval` | attention dropout also applied at evaluation time | yes | `test_eval_is_deterministic_and_dropout_only_acts_in_training` |
| `no-residual` | the skip path silently dropped | yes | `test_receptive_field_is_exactly_num_layers_hops[G3-1]` |
| `tie-ignored` | tie_relations accepted but ignored | yes | `test_tied_ablation_really_shares` |

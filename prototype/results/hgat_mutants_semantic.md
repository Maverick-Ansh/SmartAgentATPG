# HGAT mutation check: behavioural tests only

Each mutant is a one-line edit to a copy of `src/hgat.py`; `tests/test_hgat.py` must fail on it. The two reference-equation tests are deselected (`-k "not test_layer_is_the_equation and not test_the_equation_holds"`), so only behavioural tests can kill.

**18 / 18 killed.**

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

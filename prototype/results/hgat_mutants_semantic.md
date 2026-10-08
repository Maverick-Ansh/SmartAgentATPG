# HGAT mutation check: behavioural tests only

Each mutant is a one-line edit to a copy of the prototype (mostly `src/hgat.py`); the encoder, diagnostics, ablation and oracle tests (`tests/test_hgat.py`, `tests/test_hgat_shared.py`, `tests/test_oversmoothing.py`, `tests/test_cone_ablation.py`, `tests/test_probes.py`) must fail on it. The two reference-equation tests are deselected (`-k "not test_layer_is_the_equation and not test_the_equation_holds and not hand_written and not test_one_step_works and not stage3_stack"`), so only behavioural tests can kill.

**30 / 30 killed.**

| file | mutant | what it breaks | killed | first failing test |
|---|---|---|---|---|
| `src/hgat.py` | `shared-W` | JUSTIFY reuses DRIVE's projection: one W for both directions | yes | `test_relations_own_separate_parameters` |
| `src/hgat.py` | `one-adjacency` | every relation reads the DRIVE edge set: direction collapsed | yes | `test_drive_hears_the_fanin_and_justify_hears_the_fanout` |
| `src/hgat.py` | `undirected` | each relation sees the union of both edge sets | yes | `test_drive_hears_the_fanin_and_justify_hears_the_fanout` |
| `src/hgat.py` | `reversed-messages` | messages flow target -> source: DRIVE hears the fan-out | yes | `test_attention_is_a_distribution_per_relation_and_target` |
| `src/hgat.py` | `global-softmax` | attention normalised over all edges of the relation, not per target | yes | `test_attention_is_a_distribution_per_relation_and_target` |
| `src/hgat.py` | `source-softmax` | attention normalised over the edges leaving a node, not entering it | yes | `test_attention_is_a_distribution_per_relation_and_target` |
| `src/hgat.py` | `self-message` | the message is the target's own state W_r h_i, not the neighbour's | yes | `test_full_loss_trains_both_relations_in_every_layer` |
| `src/hgat.py` | `no-phi` | the gate-type pair term is dropped from the logit | yes | `test_phi_row_is_receiver_type_then_sender_type` |
| `src/hgat.py` | `phi-unordered` | phi indexes the pair (t_j, t_i): NAND-reads-PI == PI-read-by-NAND swapped | yes | `test_phi_row_is_receiver_type_then_sender_type` |
| `src/hgat.py` | `a-layout` | a_r sliced in the wrong order: target and neighbour halves swapped | yes | `test_a_r_is_laid_out_target_then_neighbour` |
| `src/hgat.py` | `no-leaky` | LeakyReLU removed from the attention logit | yes | `test_attention_depends_on_the_target_not_only_its_neighbours` |
| `src/hgat.py` | `unstable-softmax` | the max shift removed: exp() of a raw logit | yes | `test_segment_softmax_sums_to_one_and_survives_huge_logits` |
| `src/hgat.py` | `sum-relations` | relations summed into one block instead of concatenated | yes | `test_empty_neighbourhood_is_an_exact_zero_block` |
| `src/hgat.py` | `no-activation` | sigma dropped: each relation block is linear in its messages | yes | `test_each_relation_block_lies_in_the_range_of_sigma[elu--1.0-inf]` |
| `src/hgat.py` | `edge-logit-only` | edge features enter the logit but not the message | yes | `test_edge_features_reach_a_single_input_gate_only_when_enabled` |
| `src/hgat.py` | `dropout-in-eval` | attention dropout also applied at evaluation time | yes | `test_eval_is_deterministic_and_dropout_only_acts_in_training` |
| `src/hgat.py` | `no-residual` | the skip path silently dropped | yes | `test_receptive_field_is_exactly_num_layers_hops[G3-1]` |
| `src/hgat.py` | `tie-ignored` | tie_relations accepted but ignored | yes | `test_tied_ablation_really_shares` |
| `src/hgat.py` | `shared-not-shared` | shared_weights builds K blocks: parameters scale with K, step 0's block reused | yes | `test_only_a_shared_encoder_can_change_k_at_run_time` |
| `src/hgat.py` | `steps-override-ignored` | encode(num_steps=K') silently runs the built K | yes | `test_only_a_shared_encoder_can_change_k_at_run_time` |
| `src/hgat.py` | `input-reinjected` | the shared loop adds H_0 back at every step (an undocumented input injection) | yes | `test_shared_k4_is_a_stack_of_four_copies_of_one_block` |
| `src/hgat.py` | `hidden-records-message` | return_hidden records the message, not the state | yes | `test_runs_on_encoder_states` |
| `src/hgat.py` | `attention-last-step-only` | return_attention keeps only the last step | yes | `test_editing_the_block_changes_every_step` |
| `src/hgat.py` | `injection-ignored` | input_injection=True silently runs the plain shared loop | yes | `test_input_injection_is_off_by_default_and_adds_no_parameters` |
| `src/hgat.py` | `injection-of-previous-state` | injection adds H_{k-1} (a doubled skip) instead of H_0 | yes | `test_injection_adds_the_input_not_the_state` |
| `src/oversmoothing.py` | `cosine-keeps-diagonal` | mean pairwise cosine counts each row against itself | yes | `test_orthonormal_rows_read_as_no_collapse` |
| `src/oversmoothing.py` | `variance-over-features` | node variance taken across features instead of across nodes | yes | `test_identical_rows_read_as_full_collapse` |
| `src/probes.py` | `branch-hops-unshifted` | a branch fault's FO hops counted from branch_to, not from the driver | yes | `test_c17_cone_labels_branch_fault_by_hand` |
| `src/probes.py` | `side-hops-no-justify-hop` | side-input distance forgets the last JUSTIFY hop back from the reader | yes | `test_c17_side_input_hops_by_hand` |
| `scripts/hgat_depth_probe.py` | `mask-not-applied` | the no-cone ablation silently keeps the cone columns | yes | `test_the_probe_items_use_the_mask` |

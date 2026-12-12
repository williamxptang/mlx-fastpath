# PromptCache v3: deliberate breaks (0.1.13-0.1.25)

Each row removes or weakens one rule in `mlx_fastpath/prompt_cache.py` (one at a time, restored after), runs
`tests/test_prompt_cache.py`, and names the tests that failed. Run by the author with a script that patches the file
in place; the patch is the "change" column.

| Version | Change | Failing tests |
|---|---|---|
| 0.1.13 | no junction threshold (`>= 0`) | `test_no_snapshot_where_a_prompt_leaves_a_stored_one_less_than_512_tokens_in` (0.1.16: replaced by `test_checkpoint_where_a_prompt_leaves_a_stored_one_needs_512_tokens_past_the_reused_part`) |
| 0.1.13 | no junction mark | `test_third_question_on_a_document_reuses_it_up_to_where_the_second_left_the_first` |
| 0.1.13 | prefill chunks relative to the segment, not the grid | `test_prefill_after_a_reused_prefix_runs_on_the_block_grid` |
| 0.1.13 | owner not moved behind a new snapshot | `test_snapshots_are_evicted_before_the_prompt_they_belong_to` |
| 0.1.13 | a dropped owner keeps its snapshots | `test_replacing_a_prompts_entry_drops_its_snapshots` |
| 0.1.13 | no room made for the engine's tail | `test_growing_working_copy_evicts_even_without_a_new_checkpoint` |
| 0.1.13 | tail always fed as 1 token after a prefill to `len - 1` | `test_new_chat_prompt_costs_at_most_one_model_pass_more_than_its_prefill_blocks` |
| 0.1.13 | no replacement on insert | `test_entry_saved_again_at_the_same_tokens_replaces_the_old_one`, `test_replacing_a_prompts_entry_drops_its_snapshots` |
| 0.1.13 | snapshot restore without cutting the owner's KV | `test_new_conversation_reuses_the_saved_system_turn` |
| 0.1.13 | no snapshot store refusal at `max_entries < 2` | `test_snapshots_are_not_stored_when_only_one_entry_is_allowed` |
| 0.1.13 | waiting snapshot bytes not counted | `test_snapshots_waiting_for_their_prompt_count_in_the_budget_during_prefill` |
| 0.1.13 | no budget check after a snapshot copy | same |
| 0.1.13 | no pre-drop of waiting snapshots before the owner | `test_snapshot_that_does_not_fit_next_to_its_prompt_is_not_stored`, the budget test above |
| 0.1.13 | survived: owner-liveness check in `_store_snapshot` removed (unreachable; kept as a defensive skip) | none |
| 0.1.13 | survived, then removed: an owner-size guard in `_store_snapshot` (redundant with the pre-drop) | none |
| 0.1.15 | no fallback when a snapshot can't be restored | `test_snapshot_that_cannot_be_restored_falls_back_to_a_shorter_entry` |
| 0.1.15 | owner not touched on a restore | `test_restoring_a_snapshot_keeps_its_prompt_from_being_evicted_next` |
| 0.1.15 | latest instead of earliest waiting snapshot dropped | `test_snapshots_that_do_not_all_fit_keep_the_latest` |
| 0.1.15 | old tail formula (grows from `offset`) | `test_tail_growth_estimate_matches_how_the_kv_cache_grows` |
| 0.1.15 | evict before dropping replaced entries | `test_extending_a_stored_prompt_does_not_evict_another_entry` |
| 0.1.15 | no setting validation | `test_settings_that_cannot_work_are_refused` (3 rows) |
| 0.1.16 | waiting snapshots never dropped | `test_pending_snapshots_stay_within_the_budget_when_nothing_stored_can_be_evicted` |
| 0.1.16 | owner store ignores the tail | `test_entry_that_would_be_evicted_for_the_engines_last_pass_is_not_stored`, `test_growing_working_copy_evicts_even_without_a_new_checkpoint` |
| 0.1.16 | tail counts any cache kind | `test_tail_growth_estimate_matches_a_sliding_window_cache_past_its_window` |
| 0.1.16 | restore copies the whole KV buffer | `test_restored_snapshot_copies_only_the_kv_rows_it_needs` |
| 0.1.16 | junction threshold `>` instead of `>=` | `test_checkpoint_where_..._needs_512_tokens_past_the_reused_part[512-512]` |
| 0.1.18 | restore reserves the owner's full size | `test_restoring_an_early_snapshot_makes_room_only_for_the_rows_it_copies` |
| 0.1.18 | a snapshot copied with no room for it | `test_pending_snapshots_stay_within_the_budget_when_nothing_stored_can_be_evicted[0.5]` |
| 0.1.19 | no check that a snapshot's prompt entry can fit before taking it | `test_nothing_stored_is_evicted_for_snapshots_of_a_prompt_whose_entry_cannot_fit` |
| 0.1.19 | waiting snapshots kept although their prompt's entry can't fit | same |
| 0.1.20 | junction measured from 0, not from the reused part | `test_junction_needs_512_tokens_past_a_reused_snapshot` |
| 0.1.20 | `_drop` skips the per-type byte counter | `test_byte_counters_equal_the_stored_entries_after_evictions_replacements_and_snapshot_drops` |
| 0.1.20 | `_drop` skips the total byte counter | `test_stored_states_and_working_copy_stay_within_the_budget`, `test_fetched_copy_counts_against_the_budget`, `test_growing_working_copy_evicts_even_without_a_new_checkpoint` |
| 0.1.20 | survived, then removed: a second "no room" skip after `_keep_budget` (unreachable behind the "its entry can't fit" check) | none |
| 0.1.20 | survived, then removed: no snapshots in `prepare` at `max_entries < 2` (`_store_snapshot` already refuses them; not observable) | none |
| 0.1.22 | budget helper counts the working copy once, not twice, when dropping waiting snapshots | `test_nothing_stored_is_evicted_for_snapshots_of_a_prompt_whose_entry_cannot_fit` |
| 0.1.22 | no waiting-snapshot drop in the budget helper | the two `test_pending_snapshots_stay_within_the_budget...` cases and the test above |
| 0.1.22 | no drop of waiting snapshots before the entry is stored (tail growth) | `test_snapshots_make_way_for_their_entry_when_the_engines_last_pass_grows_the_kv` |
| 0.1.22 | removed: the budget helper's second drop loop (unreachable after the first) | n/a |
| 0.1.23 | default snapshot spacing 1024 instead of 2048 | `test_new_question_on_a_long_document_reuses_it_up_to_the_last_2048_boundary_by_default` |
| 0.1.23 | no cap on waiting snapshots | `test_no_more_snapshots_wait_than_can_be_stored` |
| 0.1.23 | snapshot store does not keep room for its owner | `test_storing_a_snapshot_with_no_room_beside_its_entry_leaves_the_entry` |
| 0.1.25 | a stored entry is the working cache itself, not a copy | `test_mtp_run_with_rejected_drafts_leaves_the_stored_prompt_as_it_was` |
| 0.1.25 | a fetched entry is handed out without a copy | `test_mtp_run_with_rejected_drafts_leaves_the_stored_prompt_as_it_was` |

The two 0.1.25 breaks are not specific to MTP: they also fail the plain-decoding repeat tests. The rollback of
rejected drafts is the engine's code, not the cache's, so there is no cache rule that only a rejected draft exposes;
the 0.1.25 test checks that the engine's rollback on the working copy never reaches a stored or fetched entry.

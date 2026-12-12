# PromptCache v3 on the M5: shared-start benchmark (2026-12-06)

Same machine, model, scenarios and settings as `../v2/results.md` (Apple M5 24 GB, `Qwen3.5-2B-oQ4e-mtp`, MTP depth
2, `../v2/scen.py`, 5 rounds, 32 new tokens, greedy, 1.5 GB budget, every stack at `taskpolicy -b nice -n 10`, one at
a time behind a 60 s free-memory / no-swap-growth / no-other-model gate). Stacks run in one session: fastpath 0.1.13
with the cache, 0.1.13 without it, 0.1.12 with the cache (the v2 code, same-session baseline), oMLX. No watchdog
kill, swap flat, fastpath peak 4.5 GB (0.1.12: 4.7 GB). Raw `results.jsonl`; scripts in this folder (paths are the
staging machine's; `fp_client.py` also records MLX's buffer pool and every `clear_cache` the cache asks for).
mlx-lm is not in this table: it was measured in v2 (`../v2/results.md`) and not rerun.
Checkpoint spacing: v2's plan asked for a checkpoint at every 1024-token block boundary (built as the last boundary
only); on hybrid models v3 replaces it with snapshots every `snapshot_every` = 2048 tokens (tunable, like
DeepSeek-V4's periodic checkpoint p) plus the junction snapshot. Prefill chunks stay on the 1024-token grid.

TTFT (s): median of rounds 1-4 [range]; round 0 is the cold first request.

| Scenario | fastpath 0.1.13 cache | fastpath no cache | fastpath 0.1.12 cache | oMLX |
|---|---|---|---|---|
| new4k | 1.081 [1.076-1.086] | **1.079** [1.068-1.087] | 1.095 [1.090-1.135] | 1.853 |
| doc4k | **0.065** [0.056-0.091] | 1.058 | 0.321 | 0.181 [0.153-0.197] |
| doc16k | **0.085** [0.058-0.669] | 4.549 | 0.372 | 0.216 [0.207-1.351] |
| sys | **0.191** [0.188-0.196] | 0.540 | 0.205 | 0.544 |

- Shared start: doc4k 16x and doc16k 54x faster than no cache, 2.8x / 2.5x faster than oMLX (medians); 4.9x / 4.4x
  faster than 0.1.12. Reuse per round, doc16k: 2048 (round 0, from doc4k's snapshot), 14336 (round 1, the last
  2048 snapshot), then 16004 (rounds 2-4, the junction snapshot round 1 stored where it left round 0). doc4k reused
  4003 from round 1 on: doc16k's round 0 had left doc4k's prompt at its question, past 512 tokens, and stored a
  junction there.
- No shared start: +0.002 s (+0.2 %) vs no cache, inside the two ranges (0.1.12: +0.016 s; 0.1.8: +0.036 s, +3.4 %).
  The cache's chunks are the uncached ones plus one split at the last turn end.
- Same text as no cache in 17 of 20 cached requests; the 3 that split (sys rounds 2 and 4, doc4k round 3) split
  identically under 0.1.12, at bf16 near-ties after an off-grid reuse point (the sys turn end at 1515, the 4003
  junction). The two uncached runs (0.1.8 and 0.1.13) gave identical text.
- `clear_cache`: never called by either version (MLX's pool peaked at 1.0 GB, below the 1.5 GB budget), so its gate
  costs nothing here and stays as it is.
- Store: 26-27 entries at the end (snapshots included), 1.23-1.27 GB of the 1.5 GB budget.
- Decode (tok/s, range over all requests): fastpath 0.1.13 51-83, no cache 46-78, 0.1.12 47-77, oMLX 42-61.

Recheck after the branch-audit fixes (0.1.16: a restore copies only the KV rows it needs; waiting snapshots and the
engine's last pass in the budget), fastpath with the cache only, same session conditions (`results-0.1.16.jsonl`):
new4k 1.074, doc4k 0.062, doc16k 0.071, sys 0.186 s (median of rounds 1-4); the same reuse per round as 0.1.13; the
same 3 of 20 requests split from the uncached text; peak 4.8 GB.

Second recheck at 0.1.23 (restore reserves only the rows it copies; waiting snapshots capped and kept within the
budget), fastpath with the cache only (`results-0.1.23.jsonl`): new4k 1.079, doc4k 0.059, doc16k 0.062, sys 0.181 s
(median of rounds 1-4); the same reuse per round and the same 3 of 20 text splits as 0.1.13; peak 4.7 GB; 27 entries,
1.27 GB stored at the end.

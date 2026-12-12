# PromptCache on a real model (a second Mac, 2026-12-06)

a second Mac: M1 16 GB. Model `Qwen3.5-2B-OptiQ-4bit`, fastpath branch `prefix-cache` (measured on 0.1.3 code; 0.1.4-0.1.6 changed only the attention-only path, tests,
warnings and docs, not the Qwen3.5 path measured here), `apply()` defaults, greedy,
96 new tokens, `PromptCache(max_bytes=1.5 GB)`. `fp.generate` runs **MTP depth 2**; `fp.generate_ngram` runs n-gram
+ MTP drafting. Script `check.py`; raw rows `results.jsonl`, log `check.log`. One run per cell. Peak footprint 4.57 GB,
swap growth 0.

| Prompt | Case | Without cache (n-gram rows: first cached call, a miss) | With cache | Tokens from cache |
|---|---|---|---|---|
| 4k | exact repeat (prefill) | 8.93 s | **0.109 s** | 4,121 / 4,129 |
| 4k | follow-up turn (answer replayed + new question) | 9.19 s | **0.42 s** | 4,121 / 4,244 |
| 16k | exact repeat | 37.6 s | **0.147 s** | 16,121 / 16,129 |
| 16k | follow-up turn | 37.7 s | **0.50 s** | 16,121 / 16,244 |
| 0-16k | new conversation: same 100-token system turn, new 20-token question | 0.29 s | 0.20-0.57 s (**slower at 16k**) | 100 / 120 |
| 4k | n-gram, exact repeat (whole call, incl. 96 tokens decode) | 11.8 s (first cached call) | **2.9 s** | 4,121 / 4,129 |
| 16k | n-gram, exact repeat (whole call) | 40.6 s (first cached call) | **3.1 s** | 16,121 / 16,129 |

Cache at the end of the 16k round: 441 MiB in 3 entries (`generate`), 230 MiB (`generate_ngram`, its own cache).
Only the final cache size is recorded, not the peak of stored + working copy; the budget is not enforced inside a
prefill chunk (9B: up to ~32 MB per 1024 tokens), during decode, or while 4-bit KV is made (module docstring).

- A repeat is taken from the end of the last chat turn; the 8 generation-prompt tokens after it are prefilled again (the
  `len - 1` checkpoint would add fewer than `min_tokens` = 64, so it is not stored). Task target "≤ 1 token prefilled"
  is therefore not met for chat prompts; the time target (< 1 s) is, on this model.
- Exact repeat gives the same text as the first cached run in all 3 sizes (MTP: recorded as `same_text_as_first`; n-gram:
  not recorded, inferred from both cached rows matching or splitting from the uncached run at the same token).
- Text vs the uncached run, `generate` (MTP): **6 of 12 cached rows identical, 6 split** (size 0: new conversation; 4k:
  follow-up, new conversation; 16k: first, repeat, new conversation). n-gram: 4 of 6 identical; both 4k rows split.
  Every split was measured (`split` in `results.jsonl`): at the first differing token, one fresh uncached forward gives
  the two candidates logits **0.125 apart (one bf16 step)** for MTP, and **exactly equal (0.0)** for the n-gram split,
  with the uncached run's token on top in all. All are near-ties or exact ties tipped by the cached path prefilling the
  prompt in different pieces (checkpoint boundaries), which changes bf16 rounding; the same effect `generate_ar`
  documents. The task's "identical greedy tokens" criterion holds on the fp32 tiny model (fast tests) but not strictly
  on bf16.
- A tiny new conversation is not faster, and at 16k it was 1.9x slower (0.57 vs 0.30 s): the 20 new tokens cost about
  as much as 120, plus copying the saved state and saving new checkpoints, with a larger cache to manage.
- History: run 1 (`results-run1.jsonl`, `check-run1.log`) had no end-of-last-turn checkpoint and reused 0 tokens on
  follow-ups (the template replays the answer without the generation prompt's empty think block, so prompts agree
  only up to the last end-of-turn token). Two later runs before the audit fixes are not kept.

## Slow test (tests/test_model_slow.py, `test_prompt_cache_answers_a_repeated_long_prompt_at_once`)
On a second Mac with the 2B (`MLX_FASTPATH_MODEL`): 16k prompt, prefill 37.17 s -> 0.141 s, cached repeat = first cached run,
cache 208 MB, peak 3.83 GB, no swap; passed (`slow-2b.log`). It compares cached vs cached on purpose (bf16 near-ties,
above).

## Design change needing the owner's OK
Step 3 proposed storing the `len - 1` entry 4-bit above 24k ("owner's call"). The branch stores every entry in bf16
instead (audit round 2: the 4-bit copy was never evaluated, so it held its bf16 inputs while counted at 4-bit size; it
split reuse across 24k; and for chat prompts it was almost never stored, since `len - 1` adds < 64 tokens to the last
turn). Cost: an entry must fit twice in `max_bytes`, so on the 9B the 2 GB default caches prompts up to ~31k tokens.

## Not done (need the owner's go)
- The 9B on the M5 (task target "TTFT < 1 s on the 9B"): not run.
- `mlx-fastpath serve` TTFT and the oMLX table row: not re-measured.
- Prompts above 24k on a real model (the 4-bit KV path): not run; the tiny-model test covers it (entries stay bf16, the
  engine quantises after prefill as without the cache).
- Fast tests run plain decoding, except one (0.1.25) that stands in an MTP head whose drafts are all rejected: MTP
  runs that reject drafts, stored and fetched, leave the stored prompt giving the uncached tokens
  (`test_mtp_run_with_rejected_drafts_leaves_the_stored_prompt_as_it_was`; the engine's partial-accept path only). MTP and n-gram+MTP on a real model are
  covered by this check.

## Plan steps done differently (recorded at 0.1.25)
- Step 3's test (a tail prefilled onto a `QuantizedKVCache` is lossless within the 4-bit policy) belonged to the
  proposed 4-bit entries. With bf16 entries the cache never prefills onto a quantised cache, so it was not written;
  `test_quantised_kv_gives_the_uncached_tokens_and_stores_bf16` checks the bf16 design instead.
- Step 7's results are in this folder (`research/prompt_cache/`, later `v2/` and `v3/`), not in the oMLX study folder
  the plan named.

## Tests seen failing
`mutations.md`: 20 deliberate breaks, each caught by at least one fast test.

# llama-server prompt cache — baseline (Plan 4 step 2), 2026-12-07

Everything on PC-02: llama.cpp 8e821c7 unpatched (`/opt/llama/llama.cpp/build/bin/llama-server`), RTX 3060 Ti,
unit `fp-bench` on :8081 (`-ngl 99 -c 131072 -np 2 -fa on --jinja -t 12 -lv 4`, E2B also
`-ot per_layer_token_embd=CPU`), client `client.py` on PC-02 itself (`run-baselines.sh`), 6 rounds, 16 new tokens
per call, greedy, thinking off. qwen4-server stopped for the run (owner). Raw rows: `runs/pc02/base-*.jsonl`.

## Reuse (`timings.cache_n`, tokens) — the NAR problem reproduces on both models

| scenario | Qwen3.5-0.8B UD-Q4_K_XL | gemma-4-E2B-it UD-Q4_K_XL |
|---|---|---|
| new4k (nothing shared) | 0 of 4,287 | 0–1 of 4,239 |
| doc4k, rounds 1–5 | 3,757 of 4,273 (88 %) | 4,210 of 4,226 (99.6 %) |
| doc16k, rounds 1–5 | 15,464 of 15,980 (97 %) | 15,974 of 15,990 (99.9 %) |
| sys, rounds 1–5 | 1,626 of ~2,200 (73–76 %) | 1,660 of ~2,250 (72–76 %) |
| agent r1–r5 | 85 / 87 / **66** / 91 / 92 % | 86 / 86 / 89 / 90 / 92 % |
| agent-replay r1–r5 | 84 / 73 / 66 / 90 / 83 % | 84 / 73 / 65 / 58 / 81 % |
| **nar-replay r1–r5** | **57** of 10.7k–14.1k (0.4 %) | **56** of 10.6k–14.0k (0.4 %) |

- **nar-replay:** the only checkpoints are at token 57 (the start of the bridge's single user message) and at the
  prompt end (n_ubatch + 4 and 4 before it), exactly as the code reading said. Qwen4 on qwen4-server: 45 (its own
  template). Every narrator call re-processes ~99.6 % of its prompt.
- **Hybrid exact repeats:** a DeltaNet model can only restore a checkpoint, so an identical prompt reuses up to the
  n_ubatch + 4 one (doc4k 3,757 of 4,273); E2B's sliding-window checkpoints restore to 4 tokens from the end.
- **agent (0.8B r3):** when the third turn adds a user message, reuse falls back to the system prompt (9,859): the
  Qwen3.5 template renders earlier assistant turns differently once a newer user message exists, so the prompt is
  not append-only at the token level. Gemma's template keeps it append-only (89 %).
- **agent-replay:** dropping the previous turn's thinking leaves the stored prompt inside the history, at an
  assistant message, where no checkpoint exists; reuse falls back to the last user start (9,859 / 9,506) until a
  later user start comes past it.
- **Checkpoint size:** 0.8B 19.3 MiB (18 DeltaNet layers' state); E2B 6.0 MiB (sliding-window KV).
  Server RSS 1.0 → 3.3 GB (0.8B) and 2.7 → 3.7 GB (E2B) over the run, growing with the RAM prompt cache.

## Speed of the 0.8B on the 3060 Ti

llama-bench, `-ngl 99 -fa 1`, 3 repeats (`runs/pc02/llama-bench-*.md`):

| | pp512 | pp4096 | tg128 | graph nodes |
|---|---|---|---|---|
| Qwen3.5-0.8B UD-Q4_K_XL (534 MiB) | 15,856 t/s | 17,287 t/s | **385 t/s** (2.6 ms) | 1,534 |
| gemma-4-E2B-it UD-Q4_K_XL (2.95 GiB) | 16,673 t/s | 17,784 t/s | 161 t/s (6.2 ms) | 1,551 |

- Prompt speed is the same for both (~17k t/s); writing is only 2.4× faster for a model with 6× fewer weights.
- While writing: GPU 99 % busy, 160 W, 1,920 MHz SM, PCIe 4.0 x16, no throttle reason; 1 CPU thread as fast as
  12 (384 t/s); CUDA graphs on vs off: 385 vs 332 t/s. The time is on the GPU, not the CPU or the bus.
- Reading the 522 MiB of GPU weights once takes ~1.2 ms at the card's 448 GB/s; a token takes 2.6 ms. The rest is
  the 1,534 kernels per token (~1.7 µs each on average, near the floor for a small kernel): the 0.8B is bound
  mostly by **kernel count**, partly by memory, not by compute. E2B has the same node count with 6× the weights, so
  memory dominates there. Inferred from these timings: there is no profiler on PC-02, so no per-kernel split.
- **MTP drafting** (`--spec-type draft-mtp`, our file keeps the MTP layer), 512 new tokens, 3 prompts
  (`mtp-speed.sh`): off 342–350 t/s; 3 drafts (default) 315–367 t/s, 40–53 % accepted; 2 drafts 313–389; 1 draft
  343–378 (66–81 % accepted). At most +8 %, sometimes slower: each draft step adds the MTP pass and a DeltaNet state
  checkpoint and restore.
- Not a setting problem: the fix would be fewer, fused kernels for the DeltaNet layers in llama.cpp's CUDA backend.
  It does not affect the prompt-cache work, which measures reused tokens.

# Patch A (Plan 4 steps 4–7), 2026-12-07

`patches/0001-fp-checkpoints.patch` (branch `fp-checkpoints` on PC-02's clone, commit 7d7895f on 8e821c7;
`patches/apply_patch_a.py` re-applies it as exact-text edits). Built into `build-fp/` (the units' `build/` unchanged).
- `--checkpoint-junction-min N` (default 512, 0 = off): when a new prompt leaves the slot's cached one at j (the
  shared prefix) and j is ≥ N tokens past what is reused, prefill breaks the batch at j and checkpoints there.
- `--checkpoint-every N` (default 0 = off): also a checkpoint every N prompt tokens, inside messages too.
- Both keep a 64-token gap to the previous checkpoint; eviction (`-ctxcp`) unchanged.

## Tests (PC-02, `tools/server/tests`)
- New `unit/test_checkpoint_placement.py`, 5 tests (junction reused by the next prompt; none below the minimum;
  both off = no checkpoint inside the prompt; periodic every 64 → reuse 192 of a 200-token front; same greedy tokens
  after a junction restore). Model from `LLAMA_TEST_HYBRID_GGUF` (the tiny HF presets need a download):
  **5/5 pass with Qwen3.5-0.8B (DeltaNet) and gemma-4-E2B (sliding window)**; all 5 fail on unpatched 8e821c7
  (options unknown). Breaking the patch three ways (junction never planned; no batch break at the new points;
  periodic points ignored) fails 2, 2 and 1 tests; restored 5/5.
  Sliding-window models restore one token before a checkpoint (as upstream's
  `test_completion_checkpoint_kept_after_restore` asserts), so the tests accept j − 1 or j.
- Existing `unit/test_completion.py` + `unit/test_speculative.py` on unpatched `build/` and patched `build-fp/`:
  identical per-test results (`runs/pc02/existing-*.txt`, `spec-*.txt`): 56 pass, incl. the three checkpoint
  tests and all 11 speculative tests (`test_mtp_draft_matches_target` too); the same 2 fail on both builds
  (`test_completion_stream_with_openai_library_stops` needs a 2.2 GB Phi-3.5 not fetched;
  `test_n_probs_post_backend_sampling` fails on 8e821c7 itself), 1 skipped upstream. Run with `--noconftest
  -p fp_plugin` (conftest's session fixture downloads every preset); the 9 small models fetched with aria2
  (`fetch-test-models.py`, sha256-checked) into `~/fp-bench/hf-cache`.

## Benchmark with the patch (`run-patched.sh`: junction 512, every 2048; otherwise as the baseline)

Reused tokens, rounds 0–5 (base → patch):

| scenario | Qwen3.5-0.8B | gemma-4-E2B |
|---|---|---|
| new4k | 0 → 0 | 0–1 → 0–1 |
| doc4k | 3,757 → **4,096** | 4,210 → 4,210 |
| doc16k | 15,464 → 15,464 | 15,974 → 15,974 |
| sys | 1,626 → 1,626 | 1,660 → 1,660 |
| agent | 0/9,859/11,557/9,859/14,908/16,437 → same | same |
| agent-replay | 9,859 ×4, 14,908 ×2 → same | r3 9,506 → **10,239**, r4 9,506 → **12,287** |
| **nar-replay** | 0/**57**/57/57/57/57 → 0/**2,048/4,096/6,144/4,096/4,096** | 1/56/… → 1/2,047/4,095/6,143/4,095/4,095 |

- **nar-replay against the real shared prefix** (template applied, server tokenizer, + the 25-token salt):
  3,858 / 4,223 / 6,711 / 4,219 / 4,219 for r1–r5. Patched 0.8B reuses **53 % / 97 % / 92 % / 97 % / 97 %**
  (baseline 1–1.5 %). The plan's pass mark (≥ 90 % from the third call) is met on both models; prompt time of
  r1–r5 −26 % (0.8B median 881 → 650 ms) and −27 % (E2B 864 → 630 ms).
- **All of it comes from `--checkpoint-every`.** The junction checkpoints are made (r1 at 3,858, r3 at 6,711), but
  each NAR prompt leaves the previous one at a *different* place, usually earlier, so the next prompt cannot use
  them. With 2048 spacing up to 2,047 tokens are lost per call; 4k–6k shared prefixes happened to sit just above a
  multiple. 1024 halves the worst case at twice the checkpoints.
- **agent-replay on Qwen3.5:** no change. Dropping the thinking diverges 11 tokens after the last user start (under
  the 512 minimum), and the Qwen3.5 template re-renders older assistant turns once a newer user message exists.
- **No reuse regression** in any scenario. **Cost on prompts that share nothing** (new4k, two extra checkpoints
  per 4k prompt): 0.8B 276 → 300 ms (+9 %), E2B 256 → 272 ms (+6 %), steady over all rounds: ~8–12 ms per extra
  checkpoint (state copied off the GPU). Not within noise, so the plan's "no new cost on unshared prompts" holds
  only with `--checkpoint-every` off; relative to Qwen4's ~30 s prompts it should be < 1 %, still to be measured.
- **RAM:** checkpoints per call 3.0 → 6.3 (nar-replay); server RSS at the end 3.3 → 4.2 GB (0.8B), 3.7 → 4.0 GB
  (E2B), the RAM prompt cache holding more checkpoints.

# Qwen4-35B-A3B with Patch A (Plan 4 step A6), 2026-12-07

`run-qwen4.sh` on PC-02: the qwen4-server file and flags (`--cpu-moe --moe-cache-mib 1300 -c 131072 -np 2 -fa on
--load-mode mmap --lazy-mode on --jinja -t 12`, MemoryMax 26 GiB, no swap) on :8081 with `-lv 4`; stock `build/`,
then `build-fp/` with junction 512 and `--checkpoint-every` 2048, then 1024. Rows: `runs/pc02/q4-*.jsonl`.

| scenario | reused, stock | every 2048 | every 1024 | prompt s (median r1–r5) stock / 2048 / 1024 |
|---|---|---|---|---|
| new4k | 0–13 | same | same | 12.0 / 13.0 / 13.1 |
| doc4k | 3,764 | **4,096** | **4,096** | 1.49 / 1.29 / 1.35 |
| doc16k | 15,471 | 15,475 | 15,475 | 1.61 / 1.63 / 1.63 |
| sys | 1,635 | 1,639 | 1,639 | 2.41 / 3.29 / 3.32 |
| agent | 9,756 … 16,322 | same | same | 5.59 / 5.57 / 8.50 |
| agent-replay r3/r4 | 9,756 / 9,756 | 10,240 / 12,288 | 11,264 / 12,288 | 16.6 / 15.2 / 14.7 (r3) |
| **nar-replay r1–r5** | **66** each | 2,048 / 4,096 / 6,144 / 4,096 / 4,096 | **3,072** / 4,096 / 6,144 / 4,096 / 4,096 | **34.5 / 28.8 / 27.2** |

- **NAR:** reuse 66 → 91–97 % of the shared prefix on calls r2–r5 at both spacings (r1: 53 % at 2048, 79 % at
  1024); narrator prompt time −16 % (2048) and −21 % (1024). The pass mark (≥ 90 % from the third call) is met on
  Qwen4. Less time saved than tokens reused (30 %), because of the next point.
- **Each extra batch costs ~0.65 s on Qwen4, however small.** Log of one sys call (stock vs 1024): stock 504 tokens
  in 1.52 s + the 4-token tail 0.66 s; patched 409 tokens 1.38 s + **95 tokens 0.89 s** (the break at 2048) + tail
  0.66 s. A 4,298-token prompt takes 9 ubatches of 512 in 12 s (~1.3 s each). With `--cpu-moe` the expert weights
  are in RAM and are sent to the GPU for each prompt ubatch, so the time goes on batches, not tokens. A checkpoint
  break that splits a ubatch adds one: sys +0.9 s, new4k +1.0 s, agent at 1024 +3 s per call. The checkpoint itself
  (63.1 MiB of DeltaNet state) costs ~50 ms.
- **RAM:** checkpoint 63.1 MiB; up to 10.7 per call at 1024 spacing; no eviction by the 32-per-slot cap; server RSS
  peak 26.6 (stock) / 27.3 / 27.5 GB against MemoryMax 27.9 GB (RSS includes the mmap'd model pages, which the
  kernel can drop); no OOM in the unit or kernel log; VRAM 7.7 GB in all three.
- **Consequences:** (1) periodic checkpoints should sit on ubatch boundaries so they never add a batch: fastpath's
  "prefill chunks stay on the grid wherever a prompt resumes" (PromptCache v3) is the rule to port; (2) the batch
  cost suggests a larger `-ub` would speed every Qwen4 prompt on this machine (fewer weight uploads), VRAM permitting
  — not measured yet.

# Patch A2, Qwen4 ubatch size, Qwen4 MTP drafting (Plan 4 A2 / B0 / B1), 2026-12-07

## Patch A2: periodic checkpoints on natural batch starts (`patches/0002-fp-checkpoints-a2.patch`, fp-checkpoints fe37a3e)
`--checkpoint-every N` now takes the first prompt batch start at least N tokens past the previous checkpoint and
never breaks a batch for it (the junction keeps its one break). Tests on PC-02:
- `test_periodic_checkpoints_sit_on_batch_starts` (spacing 128, 48-token batches → checkpoints at 48 and 192):
  fails on the Patch A build, passes on A2. All 6 placement tests pass on Qwen3.5-0.8B and gemma-4-E2B.
- Mutants (each rebuilt, 0.8B): junction never planned 2 failed · no junction break 2 · periodic ignored 2 ·
  Patch A's forced breaks 1 · spacing ignored 1 · restored 6 passed. (At spacing 64 the spacing mutant survived:
  the existing 64-token minimum gap hid it, so the test moved to 128.)
- Existing `test_completion.py` + `test_speculative.py`: identical on stock and A2 (56 passed; the same two known
  failures, one skip).

## Qwen4 prefill vs `-ub` (stock build, `run-qwen4-ub.sh`, 6 rounds, median of rounds 2–6)
| `-ub` | MoE cache | new4k prompt s | sys prompt s | decode chat/code/edit/narrate tok/s (3 runs) | VRAM |
|---|---|---|---|---|---|
| 512 (current) | 1300 MiB | 12.7 | 2.62 | 28.6 / 26.9 / 23.3 / 31.5 | 7.7 GB |
| **1024** | 1300 MiB | **9.6 (−25 %)** | 1.83 | 28.4 / 27.0 / 24.6 / 31.0 | 7.8 GB |
| 2048 | 1300 / 900 MiB | — | — | does not start / CUDA OOM on the first prompt | — |
| 2048 | 500 MiB | 6.9 (−46 %) | 2.62 | chat 18.7 (1 run, −31 %) | 7.5 GB |

`-ub 1024` is free prefill speed: same decode, same VRAM headroom. `-ub 2048` only fits by shrinking the MoE
cache, which costs more decode than it saves prefill for chat use. Greedy text is identical between ub sizes on
short prompts; the 14k-token narrate prompt gives other text (different batching, numerics only).

## B1: MTP drafting on Qwen4 (`run-qwen4-mtp.sh`, `decode.py`, 512 tokens, greedy, 3 runs, median tok/s)
`--spec-type draft-mtp` does not start at the qwen4-server setting (`--moe-cache-mib 1300`, `-c 131072 -np 2`): the
MTP context needs ~500 MiB more VRAM (256 MiB draft KV + 244 MiB compute buffer); q8_0 draft KV
(`-ctkd/-ctvd`) and a 1000 MiB MoE cache are not enough. It starts at 700 MiB:

| setting | chat | code | edit | narrate | acceptance chat/code/edit/narrate |
|---|---|---|---|---|---|
| none, MoE cache 1300 (qwen4-server today) | **28.6** | **26.9** | **23.3** | **31.5** | — |
| none, MoE cache 700 | 21.9 | 22.3 | 20.3 | 24.1 | — |
| draft-mtp n-max 1, cache 700 | 22.8 | 22.6 | 21.9 | 23.2 | 0.84 / 0.96 / 1.00 / 0.66 |
| draft-mtp n-max 2, cache 700 | 20.3 | 21.8 | 21.8 | 19.9 | 0.62 / 0.75 / 0.89 / 0.45 |
| draft-mtp n-max 3, cache 700 | 17.0 | 18.9 | 15.8 | 14.4 | 0.45 / 0.57 / 0.68 / 0.28 |

- **MTP does not pay on this machine.** Against the same 700 MiB baseline, depth 1 gives +4 % chat, +1 % code,
  +8 % edit, −4 % narrate; depth 2–3 are slower. Against qwen4-server's real setting (1300 MiB, no MTP) every
  MTP setting is 15–30 % slower, because the VRAM it needs comes out of the MoE cache.
- Why acceptance does not turn into speed: with `--cpu-moe` the experts run on the CPU, and a verify batch of k+1
  tokens routes to up to k+1 different expert sets, so the CPU MoE work per step grows with k; the draft saves
  little of a step whose cost is mostly those experts. (Fastpath's +72 % on the 9B was a dense model fully on the
  GPU.)
- Greedy text: edit is identical in all settings; chat/code/narrate differ between `none` and MTP (and narrate even
  between runs of `none` at 700 MiB). With the experts split between CPU and a changing GPU cache, the numerics
  depend on batch shape and cache state, so byte-identical output is not a usable check here.
- B2 (32k draft vocab) would make the draft step cheaper, not the verify step, so it cannot fix this; not pursued
  on Qwen4/PC-02 unless the experts move to the GPU.

## Qwen4 prompt cache with A2 at `-ub 1024` (`run-qwen4-a2.sh`, SRV="-b 2048 -ub 1024", 6 rounds)
Reuse (`cache_n`) and prompt seconds per round, r0–r5:

| scenario | stock | A2, every 2048 | A2, every 1024 |
|---|---|---|---|
| nar-replay reuse | 13, 73 × 5 | 13, 2,125 / 3,878 / 5,926 / 3,878 / 3,878 | same as 2048 |
| nar-replay prompt s | 23.0, 30.4 / 31.2 / 35.7 / 35.9 / 35.7 | 27.4, 19.9 / 17.5 / 15.1 / 26.3 / 32.8 | 27.5, 29.4 / 19.7 / 17.0 / 26.7 / 32.9 |
| doc4k / doc16k reuse | 3,259 / 14,966 | **4,273 / 15,980** (whole prompt) | same |
| new4k prompt s, r2–r5 | 11.8 / 8.1 / 8.3 / 8.9 | 10.0 / 9.9 / 10.1 / 9.1 | 8.1 / 11.3 / 10.4 / 9.1 |
| sys prompt s, median r1–r5 | 1.77 | 2.42 | 1.74 |

- **NAR narrator calls r1–r5: mean 33.8 s → 22.3 s (2048) / 25.1 s (1024), −34 % / −26 %**, at the same reuse,
  so the gap between the two columns is run-to-run noise (r1 at the same 2,125 reused tokens: 19.9 vs 29.4 s).
  Patch A at `-ub 512` (A6) gave −16 / −21 % on medians.
- **With A2 the spacing follows `-b`:** at `-b 2048` both settings place checkpoints only at 2048-token batch
  starts (identical reuse). That caps NAR reuse at the 2048 grid below each junction (3,878 on r4/r5, 27 % of the
  prompt, where Patch A at 1024 reused 4,096–6,144). A finer grid needs a smaller `-b` (e.g. `-b 1024`), which A2
  no longer pays for with extra batches: worth one run.
- Unshared prompts (new4k): +0–1 s per 4k prompt with checkpoints on (two 63 MiB state copies), inside the noise
  of this machine (stock r1–r5 itself ranges 8.1–15.4 s). sys: no cost.
- Noise: prompt times on Qwen4 vary ±30 % between identical calls (mmap'd experts, `--lazy-mode`, the MoE
  cache's contents); 3+ runs and medians or means over rounds are the minimum for any claim here.

## Recommended qwen4-server flags (from these runs; the restart is the owner's decision)
`-b 2048 -ub 1024` (prefill −25 %, decode unchanged) and, with the A2 build, `--checkpoint-junction-min 512
--checkpoint-every 2048` (NAR narrator: −30 % tokens, −27 % compute, −16 % wall; the rest is SSD reads, see
the disk-read section below). Keep `--moe-cache-mib 1300`; no MTP (`--spec-type none`).

## A2 at `-b 1024 -ub 1024` (`run-qwen4-a2.sh`, SRV="-b 1024 -ub 1024", 6 rounds)
| scenario | stock | A2, every 2048 | A2, every 1024 |
|---|---|---|---|
| nar-replay reuse r1–r5 | 73 × 5 | 2,125 / 3,878 / 5,926 / 3,878 / 3,878 | **3,149** / 3,878 / 5,926 / 3,878 / 3,878 |
| nar-replay tokens processed r1–r5 | 10.7k / 12.5k / 13.2k / 13.5k / 14.1k | 8.6k / 8.7k / 7.4k / 9.7k / 10.3k | 7.6k / 8.7k / 7.4k / 9.7k / 10.3k |
| nar-replay prompt s, mean r1–r5 | **23.9** | 25.9 | 27.0 |
| agent prompt s, mean r1–r5 (same 1.4–1.7k tokens processed in all three) | 3.6 | 7.6 | 9.0 |

- **A finer grid adds almost nothing:** only r1 gains (3,149 vs 2,125). r2–r5 reuse the same 3,878–5,926 tokens at
  both spacings; that is where these prompts leave the cached ones, not a grid limit. Keep `-b 2048`.
- **Prompt time on Qwen4 does not follow the work done.** Agent calls process the same tokens and make the same
  checkpoints in all three columns, yet take 3.6 / 7.6 / 9.0 s; stock NAR took 33.8 s in the `-b 2048` run and
  23.9 s here, both processing the full prompt. A2 cuts the tokens the narrator processes by ~30 % in both runs,
  but its time saved was −26…−34 % in the first run and none in this one.
- Likely cause (inferred, not measured): the GGUF is 36 GB and fp-bench's MemoryMax is 27.9 GB, page cache
  included, so the mmap'd expert pages cannot all stay in RAM and each call re-reads some from the SSD; how much
  depends on what earlier calls left cached. To settle it: watch the unit's disk reads per call
  (`/sys/fs/cgroup/system.slice/fp-bench.service/io.stat`) and alternate settings call by call instead of block by block.
- So on Qwen4/PC-02: the prompt cache's token savings are real and repeatable (tests + both runs); the wall-clock
  gain is not established. `-ub 1024`'s prefill gain (6-round sweep, 12.7 → 9.6 s) is the steadier result, but it
  came from one block per setting as well.

## Where Qwen4 prompt time goes: tokens and SSD reads (`run-qwen4-io.sh`, client `--disk sda`)
Stock and A2 (every 2048), `-b 2048 -ub 1024`, 6 rounds of new4k / sys / agent / nar-replay; per call the MB read
from the model's disk (sda = the EVO, Samsung 860 EVO M.2 on SATA, `/proc/diskstats`) and the server's major
faults. A least-squares fit over all 48 calls:

**prompt s = 1.59 s per 1,000 tokens processed + 3.38 s per GB read from the EVO + 1.3 s (R² = 0.992)**

- The EVO delivers the mmap'd expert pages at ~300 MB/s (page faults, not sequential reads). A call reads
  0 to 7.9 GB: new4k took 8.4 s with 0.1 MB read and 33.7 s with 7.9 GB, the same 4.3k tokens.
  The GGUF (36 GB) does not fit fp-bench's MemoryMax (27.9 GB, page cache included), so experts that a
  prompt needs and earlier calls evicted are read again. This is the "noise" of the earlier runs.
- **NAR narrator r1–r5:**

| | mean s | tokens processed | GB read | s without the reads |
|---|---|---|---|---|
| stock | 23.2 | 12,801 | 0.71 | 20.8 |
| A2, every 2048 | 19.4 (−16 %) | 8,941 (−30 %) | 1.25 | **15.2 (−27 %)** |

  A2's saving in compute is −27 %, in line with the tokens. Part of it is eaten by extra reads: checkpoints
  (63 MiB each, 5–6 per NAR call) take RAM from the same 27.9 GB, so more expert pages are evicted.
- Consequences for qwen4-server: (1) the prompt-cache gain is real (−27 % compute, −16 % wall in this run);
  (2) the largest remaining cost on this machine is re-reading experts from the EVO, which is a memory-size
  problem, not a kernel one. Options: a quant whose experts fit in RAM with room for the KV/checkpoints (~≤ 22 GB
  file), or fewer resident RAM users next to the server. `--checkpoint-every` should stay coarse (2048) because
  each checkpoint costs page cache.

## Candidate qwen4-server setup (`run-qwen4-fast.sh`): A2, every 2048, `-b 2048 -ub 1024`, `--cache-ram 2048`
llama-server keeps up to 8 GB of saved prompts in RAM by default; inside the 27.9 GB cap that pushes the 20.4 GB
of experts out of the page cache. Capping it at 2 GB (mean r1–r5; stock = `q4-io-base`, ub 1024, default cache-ram):

| scenario | stock: s / GB read | A2: s / GB read | **A2 + cache-ram 2048: s / GB read** |
|---|---|---|---|
| nar-replay (narrator) | 23.2 / 0.71 | 19.4 / 1.25 | **15.5 / 0.23 (−33 %)** |
| agent | 4.9 / 0.26 | 5.9 / 0.62 | **3.9 / 0.10 (−20 %)** |
| sys | 2.0 / 0.08 | 1.8 / 0.05 | 1.9 / 0.07 |
| new4k (nothing shared) | 8.6 / 0.10 | 14.8 / 1.98 | 9.2 / 0.26 (+7 %) |

Decode (decode.py, 3 runs, median; stock = `q4-mtp-none`, ub 512): chat 28.6 → 27.9, code 26.9 → 27.6, edit
23.3 → 24.2, narrate 31.5 → 31.3 tok/s: unchanged, same greedy text. RSS peak 24.1 GB (A2 alone 26.4 GB).
Same reuse as A2 (the checkpoints live in the slots, not in the saved-prompt cache).

# KV cache compression on Qwen4 (`run-qwen4-kv.sh`), 2026-12-07 — workloads: agent / coding (not NAR)
Live setup (A2, `-b 2048 -ub 1024`, `--cache-ram 2048`, every 2048) with the KV cache type changed; the VRAM a smaller
KV cache frees goes to the MoE cache (largest size that survives a 16k-token prompt). fastpath does 4-bit KV only above
24k tokens for attention bandwidth (`apply.py` LONG_CONTEXT); llama.cpp fixes the KV type per server, and on PC-02 the
gain comes from VRAM for the MoE cache, so the type is set for every prompt. DeepSeek-V4's FP8 (BF16 RoPE dims) KV:
`f8_e4m3` exists in this llama.cpp but is refused: "FP8 cache is not supported for architecture 'qwen4exp'".

| KV type / MoE cache | chat | code | edit | agent prompt (r1–r4) | agent-replay | new4k | doc16k |
|---|---|---|---|---|---|---|---|
| f16 / 1300 MiB | 28.5 | 27.5 | 24.6 | 4.31 s | 8.40 s | 8.92 s | 1.04 s |
| **q8_0 / 2700 MiB** | **34.7 (+22 %)** | **35.7 (+30 %)** | **32.0 (+30 %)** | 4.25 s | 7.84 s | 7.61 s | 0.94 s |
| q4_0 / 3400 MiB | 39.8 (+40 %) | 39.4 (+43 %) | 35.4 (+44 %) | 4.25 s | 7.66 s | 9.14 s | 1.17 s |

Decode tok/s = median of 3 runs, 512 tokens greedy. 3000 MiB (q8_0) and 3800 MiB (q4_0) did not start.

Accuracy (`llama-perplexity`, 16k context, 8k scored tokens of llama.cpp server C++ source, KL vs f16 KV):

| | PPL ratio | mean KLD | 99 % KLD | RMS Δp | same top token |
|---|---|---|---|---|---|
| f16 again (noise floor) | 1.0002 | 0.000000 | 0.00004 | 0.001 % | 100.0 % |
| **q8_0** | 1.0007 ± 0.0021 | 0.0118 | 0.176 | 3.27 % | 97.2 % |
| q4_0 | 1.0041 ± 0.0028 | 0.0194 | 0.271 | 4.23 % | 96.4 % |

- **Deployed: q8_0 with `--moe-cache-mib 2700`** (qwen4-server, `serve-fp.sh` copied here). Perplexity unchanged within
  noise; the top token changes on 2.8 % of positions (runs are deterministic: f16 vs f16 = 100 %). Live check: code
  request 35.3 tok/s warm (was ~28), VRAM 7.7 GB.
- q4_0 is a further +10–15 % decode for 6x the perplexity cost; not used for coding work. The decode gain comes
  from the MoE cache (more experts on the GPU), not from attention: prompt times barely move.

# n-gram drafting on Qwen4 (Plan 4 B3, `run-qwen4-ngram.sh`), 2026-12-07 — agent / coding output
Live setup (q8_0 KV, MoE cache 2700 MiB) with llama-server's n-gram drafters (no VRAM; drafts up to 48–64 tokens,
verified in one batch on the CPU experts). decode.py, 512 tokens greedy, median of 3 runs:

| drafting | chat | code | edit (copy file back with 3 changes) | edit acceptance |
|---|---|---|---|---|
| none | 35.6 | 34.2 | 31.3 | — |
| ngram-mod | 30.7 (−14 %) | 29.8 (−13 %) | **95.7 (3.1×)** | 1.00 |
| ngram-simple | 35.1 | 34.8 | 74.4 (2.4×) | 1.00 |
| **ngram-map-k** | **35.6** | **34.3** | **82.1 (2.6×)** | 1.00 |
| ngram-simple n6/m16 | 34.0 | 25.0 (−27 %) | 45.6 | 0.96 |

- **Deployed: `--spec-type ngram-map-k`** (qwen4-server, `serve-fp.sh`). It drafts only on real repeats of the
  context: chat/code unchanged, copy-heavy edits 2.6×. Live check: edit 72–79 tok/s (was ~31), chat 34.9.
  Correction (v0.4.18): the 2.6× held only on a slot with no unrelated earlier request; after one, the drafter lost
  the start of the new prompt and edits ran at ~1× (bug fixed by Patch B, "n-gram drafter after an unrelated request").
- ngram-mod is the fastest on edits but drafts on free text too (chat 44 %, code 22 % acceptance) and costs
  13–14 % there; its output also varies between identical runs (it learns from earlier requests).
- Long drafts are what pay: a 48-token verify batch costs about one short prompt batch, so short drafts
  (n6/m16) lose. Unlike MTP, n-gram drafts cost no VRAM, so the MoE cache stays at 2700 MiB.
- Greedy text: same as no drafting on chat and edit; code differs with map-k/simple (one 48-token draft verified
  in a batch: batch-shape numerics, as with the KV and ub changes).

# MoE cache misses on the CPU (`run-qwen4-cpushare.sh`), 2026-12-07 — agent / coding output
With `--moe-cache-mib` every expert missing from the GPU cache was uploaded over PCIe ("0% of the misses on the
CPU"): 320 expert lookups per token (40 layers × 8 of 256), ~29 % missing at 2700 MiB, ~2 MB each, so ~180 MB over
PCIe 4.0 x16 per token while the Ryzen 9 3900X (12 cores, DDR4-3200 dual channel) sat idle. The fork's
`--moe-cache-cpu-share F` lets the CPU compute a share F of the misses from RAM in parallel with the uploads.
Live setup otherwise (q8_0 KV, MoE 2700 MiB, ngram-map-k); decode.py median of 3 runs, tok/s:

| `-t` / share | chat | code | edit |
|---|---|---|---|
| 12 / 0 (before) | 35.3 | 30.6 | 79.2 |
| 12 / 0.25 | 33.9 | 30.0 | 68.5 |
| 12 / 0.5 | 38.8 | 38.8 | 74.6 |
| 12 / 0.75 (repeat) | 44.5 (42.0) | 44.4 (44.0) | 83.8 (80.9) |
| **12 / 0.9** | **47.8 (+35 %)** | **46.5 (+52 %)** | **85.2** |
| 12 / 1.0 | 36.4 | 34.9 | 79.6 |
| 16 / 0.75 · 8 / 0.75 | 39.8 · 42.9 | 41.5 · 43.8 | 71.3 · 68.1 |

- **Deployed: `--moe-cache-cpu-share 0.9`, `-t 12`.** Live check: chat 47.3, code 45.3, edit 84.0 tok/s.
  At 1.0 the GPU gets no expert work and the gain vanishes; 12 threads beat 8 and 16. PCIe ran at gen 4 x16.
- Greedy text now varies between runs (which experts the CPU vs GPU computes depends on the cache state; the
  two round differently); answers read the same in content (checked chat and code at share 0 vs 0.9). The
  prompt path (large batches) is not affected by this option.

## qwen4-server today vs this morning (agent / coding)
| | this morning (stock build, f16 KV, ub 512) | now (`serve-fp.sh`) |
|---|---|---|
| chat decode | 28.6 tok/s | **~47 tok/s (+65 %)** |
| code decode | 26.9 tok/s | **~46 tok/s (+70 %)** |
| copy-heavy edit decode | 23.3 tok/s | **~84 tok/s (3.6×)** |
| new 4k-token prompt | 12.7 s | ~7.6–9 s (−30–40 %) |
| agent prompt with a shared prefix | 4.9 s | ~3.9–4.3 s (−15–20 %) |

Later: with MTP on (`serve-fp-mtp.sh`) edits fell to 77–78 tok/s (3.3×; MTP's VRAM comes out of the MoE cache);
the A/B/C/D eval below has the current numbers.

# Quality and speed A/B: qwen4-server this morning vs now (`run-qwen4-ab.sh`, `he.py`), 2026-12-07
HumanEval, 82 of 164 problems (every second), greedy, thinking off, one answer per problem; the generated code is
tested in a locked-down unit (no network, read-only system). "This morning" = stock build, f16 KV, `-ub 512`, MoE
cache 1300 MiB, no drafting; "now" = `serve-fp.sh` (A2, `-ub 1024`, cache-ram 2048, q8_0 KV, ngram-map-k,
CPU share 0.9, MoE cache 2700 MiB).

| | this morning | now |
|---|---|---|
| **pass** | **77 / 82** | **77 / 82** (the same 5 problems fail in both) |
| decode, median per answer | 20.6 tok/s | **47.0 tok/s (2.3×)** |
| prompt, median | 2.59 s | 1.11 s |
| time per problem, median | 12.3 s | **5.0 s** |
| whole run (82 answers, ~16k tokens) | 1,095 s | **456 s (2.4× faster)** |
| identical code | 63 / 82 answers byte-identical | |

- No quality loss on this test: same pass count, same failing problems. The 19 answers that differ are worded
  or written differently and pass or fail the same way. With 82 problems, a regression of ~5 problems or more
  would show; a smaller one would not.
- HumanEval answers are short (~190 tokens), so the morning setup's decode is lower here (20.6) than in the
  512-token runs (28.6): the first tokens of each answer are the slowest.

# Qwen4 UD-Q3_K_XL vs UD-Q4_K_XL (`run-qwen4-q3.sh`), 2026-12-07 — agent / coding
Unsloth's UD-Q3_K_XL (part 1 19.36 GB; part 2, the 11 GB per-layer embedding table, is byte-identical to Q4's and
hard-linked). Experts 15.4 GB in RAM (Q4: 20.4 GB). Live setup otherwise (`serve-fp.sh`); Q3's CUDA compute buffer is
823 MiB (Q4 537 MiB), so its MoE cache is 2400 MiB (2700 does not start). Q4 numbers: he-now, q4-cs-t12s90,
q4-kv-q8_0-mc2700.

| | Q4 | Q3 |
|---|---|---|
| HumanEval 82 problems | 77 / 82 | 78 / 82 (fails: 118 120 130 132; Q4 also 108) |
| decode chat / code / edit, tok/s | 47.8 / 46.5 / 85.2 | **53.3 / 53.0 / 106.4** (+11 / +14 / +25 %) |
| new4k / doc16k / agent / agent-replay prompt, s | 7.61 / 0.94 / 4.25 / 7.84 | **6.07 / 0.60 / 2.85 / 6.22** |
| GB read from the EVO per call (same order) | 0.02 / 0.02 / 0.15 / 0.11 | 0.00 / 0.00 / 0.06 / 0.08 |
| server RSS | ~24 GB | 21.8 GB |

KL vs Q4 (f16 KV logits, 8k scored tokens of C++): Q3 f16 KV: KLD 0.037, 99 % KLD 0.55, same top 94.9 %, PPL
ratio **0.974 ± 0.004**; Q3 q8_0 KV: KLD 0.036, same top 94.7 %, PPL ratio 0.974. The KL measures distance from Q4,
not from the full-precision model; perplexity on code is 2.6 % lower than Q4's and HumanEval is equal, so no loss is
measurable for coding. Not measured: long agent sessions, other languages.

- **Deployed: qwen4-server on UD-Q3_K_XL, `--moe-cache-mib 2400`.** Live: chat 50.8, code 51.3–53.2, edit
  102–108 tok/s, VRAM 7.7 GB. Q4 files unchanged on the EVO.

## qwen4-server: this morning vs now (agent / coding)
| | this morning (stock, Q4, f16 KV) | now (fastpath setup, Q3) |
|---|---|---|
| HumanEval (82) | 77 / 82 | 78 / 82 |
| chat / code decode | 28.6 / 26.9 tok/s | **~51–53 tok/s (1.8–2.0×)** |
| copy-heavy edit decode | 23.3 tok/s | **~105 tok/s (4.5×)** |
| new 4k-token prompt | 12.7 s | **~6 s (2.1×)** |
| agent prompt, shared prefix | 4.9 s | **~2.9 s (1.7×)** |

# Q3 vs Q4, 3 sampled rounds on newer, harder code (`run-qwen4-q3q4-3r.sh`, `he.py --set lcb`), 2026-12-07
Live setup (`serve-fp.sh`; Q4 MoE cache 2700, Q3 2400), a fresh server per run (empty KV and prompt cache),
temperature 0.7, top_p 0.8, top_k 20, thinking off, one sample per problem, same seed for both models in a round,
model order alternating. Code checked in a sandbox unit (no network, read-only system, 6 s per test).
Round 1: HumanEval, every 2nd problem (82), 768 tokens, seed 1. Rounds 2 and 3: LiveCodeBench release_v6 (contests
2025-01-04 to 2025-04-06), two disjoint halves of 40 hard + 10 medium, 2048 tokens, seeds 2 and 3; a problem passes
only if every public and hidden test passes.

| round | Q4 | Q3 | solved by one model only |
|---|---|---|---|
| 1 HumanEval (82) | 78 | 78 | none |
| 2 LiveCodeBench a (50) | 7 | 4 | Q4 4, Q3 1 |
| 3 LiveCodeBench b (50) | 6 | 3 | Q4 4, Q3 1 |
| LiveCodeBench, medium (20) | 8 | 6 | |
| LiveCodeBench, hard (80) | 5 | 1 | |
| **LiveCodeBench total (100)** | **13** | **7** | **Q4 8, Q3 2 (sign test p = 0.11)** |
| decode tok/s, median (r1 / r2 / r3) | 47.1 / 48.3 / 47.9 | 52.7 / 53.0 / 53.6 |  |
| prompt ms, median (r1 / r2 / r3) | 1090 / 1571 / 1669 | 840 / 1207 / 1227 |  |
| answers cut at 2048 tokens (r2 / r3) | 3 / 4 | 6 / 4 | |

Harness check: every LiveCodeBench failure re-run with its error kept (`diag_lcb.py`, same sandbox): 134 of 172 fail
the first test (the worked example) with a well-formed but wrong answer or a crash in the model's code; none is an
output-format mismatch. Low scores are expected for 2025 contest problems with thinking off.

- Q4 leads in both LiveCodeBench rounds, almost all on hard problems; not significant at 5 % (p = 0.11, one
  sample per problem). Q3 is ~11 % faster to decode and ~25 % faster on prompts.
- **Deployed (owner's choice): qwen4-server back on UD-Q4_K_XL, `--moe-cache-mib 2700`** (survives a 16k prompt,
  VRAM 7.7 GB). Previous unit: `/opt/llama/qwen4-server.unit-before-q4.txt`. Q3 files stay on the EVO.
- "Now" in the morning-vs-now table above is therefore the Q4 column of the Q3 table: decode 47.8 / 46.5 / 85.2 tok/s
  (1.7× / 1.7× / 3.7× this morning), new 4k prompt 7.6 s (1.7×), agent prompt 4.25 s (1.15×), HumanEval 77–78 / 82.

# Which layers' experts the MoE cache holds (`run-qwen4-moetrace.sh`, `moe_trace.py`), 2026-12-07 — agent / coding
Live Q4 setup (MoE cache 2700 MiB) with `LLAMA_MOE_CACHE_TRACE`: decode.py chat / code / edit (3 runs), HumanEval every
4th problem (41), client.py agent / agent-replay / new4k (2 rounds); 438k lookups, 3.56 M expert uses in decode
lookups (≤ 8 tokens). Trace and per-layer table: `runs/pc02/moe-trace.bin`, `moe-trace-layers.json`.

- The cache is three pools, one per expert storage layout, each caching the same 13 % of its experts:
  layers 0–15 (1.81 MiB per expert, 542 slots), 16–23 (1.95 MiB, 271), 24–39 (2.20 MiB, 542): ~34 slots of 256 per layer.
- Every layer uses nearly all its 256 experts (238–255 distinct) but unevenly: half the uses come from 18–55 experts.
  Most concentrated: layers 19, 20, 15, 3, 6 (18–24 experts for half the uses). Flattest: layers 0, 14, 39 (48–55).
- Replaying the trace through a plain LRU of the same size gives 65 % decode hits (the live cache, a frequency-class LRU,
  logged ~71 % in earlier runs). Per layer: 77 % (layer 19) down to 47 % (layer 0); the flat layers 0, 14, 39 take the
  most slots (48 / 41 / 44) and still hit least (47 / 55 / 52 %).
- The best fixed set of experts for the whole run (most used first, same slots) hits only 51 %: which experts are hot
  moves with the prompt, so a cache that follows use beats any pinned choice. Pinning whole layers is worse still:
  2700 MiB is ~5 layers' experts (463–563 MiB each) and would serve 5 of 40 layers, at most 12.5 % of expert reads.
- Conclusion: no layer earns a fixed share of VRAM; the per-expert cache is the right shape.

## How much better any cache policy could do (`moe_trace.py` bound), 2026-12-08
The same trace replayed through Belady's MIN: a cache that knows every future lookup, evicts the expert needed
furthest ahead, and leaves uncached an expert needed later than every held one (misses run on the CPU, so nothing
forces it in). Lookups larger than the slots bypass, as in the cache. Decode hit rate:

| MoE cache | best fixed set | plain LRU | live ClassLRU | bound (perfect foresight) |
|---|---|---|---|---|
| **2700 MiB (live)** | 51.2 % | 65.1 % | ~71 % (log) | **82.6 %** |
| 4000 MiB | 62.3 % | 75.7 % | — | 88.8 % |
| 5400 MiB | 71.4 % | 83.7 % | — | 92.6 % |

- No policy can beat 82.6 % at 2700 MiB; the live cache is ~12 points below that. Per layer the bound is 76–89 %.
  The gap to LRU is largest on the flat layers (layer 0: 47 → 76 %, 39: 52 → 77 %, 14: 55 → 77 %) and smallest on the
  concentrated ones (19: 77 → 89 %, 20: 76 → 88 %).
- A real policy gets only part of that gap. Plain LRU gains ~10 points per +1300 MiB here, so a policy that closed half
  the gap (~77 %) would be worth about +1300 MiB of cache; the q8_0 → q4_0 KV step (+700 MiB) gave +10–15 % decode.
  Upper estimate for a better Qwen4 cache policy: ~+10 % decode, for C++ work in the fork's `llama-moe-cache.cpp`.
- Parked: Qwen4 work moves to Inkling-2-Mini next (owner, 2026-12-08). If Qwen4 returns, this is the lever left.

# Inkling-2-Mini on PC-02 (`run-inkling-base.sh`, `run-inkling-think.sh`), 2026-12-08 — agent / coding use
UD-Q4_K_XL (17.6 GB; `inkling2_loop`: 24 layers, 128 experts / 8 used, layers 6–17 run 3 passes = 48 per token,
sliding window 1024 on 5 of 6 layers). Same flags as `serve-fp.sh` (q8_0 KV, `-c 131072 -np 2`, `-ub 1024`, CPU share
0.9, ngram-map-k) with two changes it needs:
- **VRAM.** The 8 full-attention passes keep a 65k-token KV: 2176 MiB (+340 MiB sliding window), more than Qwen4's
  1360. With op offload the compute buffer is 7.8 GB (`-ub` and `-c` barely change it): ggml's scheduler keeps one GPU
  copy per CPU weight for the whole graph (`ggml-backend.cpp`, `tensor_id_copy`), and the loop reads layers 6–17's
  experts in passes 1–3, so all 12 layers' copies (12 × 648 MiB) live at once. **`--no-op-offload`** brings it to
  1.2 GB; the largest MoE cache that starts, decodes (CUDA graphs) and survives a 16k prompt is **2300 MiB**
  (2600 fails on the first decode). The cache also keys each pass apart: it counts 28.2 GB of "host experts" for
  15.2 GiB, and one expert of a looped layer can hold up to 3 slots.
- **Reasoning.** The chat template ignores `enable_thinking` and reads `reasoning_effort` (default 0.9). Even at
  `"none"` (level 0) the model reasons before every code answer (median 566 tokens per HumanEval answer), so it was
  run at `"none"` with 4096 tokens (`he.py --kwargs`); Qwen4 runs with thinking off.

| live setup, PC-02 | Inkling-2-Mini | Qwen4 Q4 |
|---|---|---|
| decode chat / code / edit, tok/s (`decode.py`, 512 tokens, 3 runs) | 23 / 22 / 22–28 | ~47 / ~46 / ~84 |
| new 4k prompt / agent prompt / agent-replay, s (median of 5) | 77.3 / 29.5 / 61.9 | 7.8 / 4.0 / 7.0 |
| HumanEval, the same 41 problems (every 4th), seed 1, temperature 0.7 | **40 / 41** | 39 / 41 |
| time per HumanEval answer, median / total | 30.1 s / 31 min | 5.4 s / 3.8 min |
| decode MoE cache hit rate (live log) | 47.8 % (2300 MiB) | ~71 % (2700 MiB) |

- **Quality ties** (2 problems only Inkling passes, 1 only Qwen4; far too few to separate them). LiveCodeBench was not
  run: at this speed its 50 problems would take ~3 h.
- **Speed: Qwen4 wins by 2× on decode, 7–10× on prompts and 5.6× per coding answer** (half the tok/s, ~3× the tokens
  from the reasoning it cannot switch off). Prompts are slow because without op offload every prompt batch runs all
  48 passes' experts on the CPU (~55 tok/s). The prompt numbers include the speed phase run with default reasoning,
  which does not change prompt processing; its decode rows are not used (the code answers went into reasoning).
- **Two fork fixes would change both numbers** (not done):
  1. *Per-pass weight copies for op offload* in `inkling2_loop` (a distinct tensor per pass so each GPU copy is freed
     after its pass): the compute buffer would drop back toward 1.2 GB and prompts would use the GPU again. Bound:
     48 × 648 MiB ≈ 31 GB over PCIe per 1024-token batch, ~1.3 s, i.e. Qwen4's range (~500–800 tok/s).
  2. *MoE cache keyed by physical layer* (passes of a layer share slots, bytes counted once). Replaying the Inkling
     trace (decode + HumanEval, 14.9 M expert uses) at the same 2300 MiB:

     | keying | best fixed set | plain LRU | bound (perfect foresight) |
     |---|---|---|---|
     | per pass (today) | 38.2 % | 41.9 % | 68.5 % |
     | by physical layer | 55.7 % | **70.4 %** | 84.7 % |

     The 8 MiB-expert group also gets 78 slots instead of 41. A 70 % hit rate is where Qwen4 runs at ~47 tok/s, but
     Inkling reads 48 × 8 experts per token (Qwen4 40 × 8) and the slower misses dominate, so expect less than 2×.
- Even with both fixes, Inkling would still spend ~3× the tokens per coding answer (it always reasons).

# MTP drafting on Qwen4 again, on the live setup (`run-qwen4-mtp-live.sh`), 2026-12-08 — agent / coding output
The first test (B1 above: f16 KV, no CPU share, MoE cache 1300) lost 15–30 %. Since then: q8_0 KV, CPU share 0.9,
n-gram drafting, and this build takes a list of drafters, so MTP can run with ngram-map-k. MTP's draft KV (q8_0) and
compute buffer come out of the MoE cache: with MTP it starts at 2000 MiB but crashes in a 16k prompt at 1800, so
the largest cache that survives is **1500 MiB** (live: 2700). decode.py, 512 tokens, median of 3 runs, tok/s:

| setting | chat | code | edit |
|---|---|---|---|
| live: ngram-map-k, MoE cache 2700 | 46.2 | 46.8 | 79.8 |
| ngram-map-k, MoE cache 1500 | 41.3 | 40.4 | 67.9 |
| **draft-mtp + ngram-map-k, n-max 1, MoE cache 1500** | **47.1** | **48.6** | 78.1 |

- **MTP now pays for itself, but not for its VRAM.** At the same 1500 MiB cache it adds +14 % chat, +20 % code,
  +15 % edit (the CPU share made the extra verify token cheaper than in B1). The 1200 MiB of MoE cache it costs takes
  almost all of that back: against the live setup it is +2 % / +4 % / −2 %, inside run-to-run noise. Not deployed.
- MTP would win if its VRAM came from somewhere other than the MoE cache (e.g. a shorter context: `-c 131072 -np 2`
  holds 1360 MiB of KV).
- Stopped by the owner during n-max 2 (partial, `q4-mtp2-mtp2.jsonl`: chat 46.4 / 48.4 / 47.6, code 50.2 on its one
  run, acceptance ~0.60–0.69); n-max 3 with p-min 0.5 and MTP without n-gram were not run.
- **This used the old MTP head.** Qwen updated the MTP weights on 2026-12-07 (Qwen/Qwen4-35B-A3B e45bb952) and
  unsloth replaced UD-Q4_K_XL shard 00001 (which holds `blk.40`) the same day; ours was downloaded on 12-06. Unsloth's
  `MTP/README.md` (B200, 3 drafts): acceptance per draft 0.87 / 0.49 / 0.16 → 0.85 / 0.68 / 0.54, speed-up 1.31× → 1.51×
  (1.63× with the separate Q8_0 head). The gain is in drafts 2–3, exactly where the old head lost here.

# Qwen4 with the updated MTP head (`run-qwen4-mtp1207-abc.sh`, `gguf_diff.py`), 2026-12-08 — agent / coding output
Qwen updated the MTP weights on 2026-12-07; unsloth replaced UD-Q4_K_XL shard 00001. Ours (sha256 `c70ce391…`) is the
earlier release; the new one (`df7f699d…`, aria2, verified) is in `UD-Q4_K_XL-mtp1207/` with shard 00002 hard-linked.
`gguf_diff.py`: the same 911 tensors, names, shapes and quant types; the bytes differ only in the 30 tensors of
`blk.40` (the MTP head, Q5_K, 566 MiB). So it is the same quant, nothing to re-quantize, and without MTP the two files
compute the same model. Old Qwen4 and Inkling are the earlier runs (owner: reuse them).

Speed, `decode.py` (512 tokens, median of 3 runs, tok/s), draft-mtp + ngram-map-k at MoE cache 1500 MiB:

| setting | chat | code | edit |
|---|---|---|---|
| live: old file, ngram-map-k, MoE cache 2700 (run-qwen4-mtp-live.sh) | 46.2 | 46.8 | 79.8 |
| old head, n-max 1 (run-qwen4-mtp-live.sh) | 47.1 | 48.6 | 78.1 |
| new head, n-max 1 | 50.6 | 52.3 | 78.7 |
| **new head, n-max 2** | **51.0 (+10 %)** | **55.3 (+18 %)** | 77.0 (−4 %) |
| new head, n-max 3, p-min 0.5 | 45.4 | 58.2 | 77.6 |

Quality, the eval of the Q3 / Q4 A/B (sampled: temperature 0.7, top-p 0.8, top-k 20, thinking off; same seeds), new
head at n-max 2 against the old file's live setup (`ab3-*-q4`):

| round | old Qwen4 | new Qwen4 + MTP 2 | only old / only new | decode median tok/s old → new | time per answer, median |
|---|---|---|---|---|---|
| HumanEval 82, seed 1 | 78 | 77 | 1 / 0 | 47.1 → **60.0** | 4.8 → 4.3 s (total 429 → 367 s) |
| LiveCodeBench a, seed 2 | 7 / 50 | 9 / 50 | 3 / 5 | 48.3 → 53.5 | 18.0 → 16.6 s |
| LiveCodeBench b, seed 3 | 6 / 50 | 6 / 50 | 3 / 3 | 47.9 → 53.4 | 19.4 → 16.0 s |
| **all** | **91 / 182** | **92 / 182** | 7 / 8 | | |

- **Quality ties** (7 vs 8 discordant problems), as it should: the draft head decides speed, not what is sampled.
  Inkling on the 41 HumanEval problems of its run: 40, old Qwen4 39, new Qwen4 39; median 30.1 / 5.4 / 4.4 s per answer.
- **MTP at depth 2 gives +10–27 % decode** on chat, code, HumanEval and LiveCodeBench answers, at −4 % on
  copy-heavy edits. Most of it is MTP itself, not the new head (corrected in v0.4.18; the first version of this note
  said the old head only tied the live setup). Tokens per target step (accepted / (generated − accepted) + 1),
  median of the speed runs:

  | setting | chat tok/s | code tok/s | tokens/step chat / code |
  |---|---|---|---|
  | live: ngram-map-k, cache 2700 | 46.2 | 46.8 | 1.00 / 1.02 |
  | ngram-map-k, cache 1500 | 41.3 | 40.4 | 1.00 / 1.02 |
  | old head, depth 1 | 47.1 | 48.6 | 1.83 / 1.88 |
  | new head, depth 1 | 50.6 | 52.3 | 1.84 / 1.91 |
  | old head, depth 2 | 47.6 | 50.2 (1 run) | 2.20 / 2.51 |
  | new head, depth 2 | 51.0 | 55.3 | 2.33 / 2.75 |

  The new head guesses as well as the old one at depth 1 (the 7 % gap there is run-to-run variation) and better at
  depth 2 (second token accepted chat 60 → 67 %, code 69 → 79 %): +6–10 % tokens per step. A step that checks 3
  tokens costs about 2× a 1-token step here (code: ~50 vs ~25 ms at cache 1500), because every token brings its own
  8 of 256 experts per layer, mostly computed on the CPU; and MTP's KV and buffers take 1200 MiB from the MoE cache
  (−11–14 % on their own).
- **Deployed 2026-12-08** (owner: deploy without measuring prompt times first): qwen4-server runs
  `serve-fp-mtp.sh` (serve-fp.sh + `--spec-type draft-mtp,ngram-map-k -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 2`)
  on `UD-Q4_K_XL-mtp1207` with `--moe-cache-mib 1500`; it survives a 16k-token prompt (VRAM 7.4–7.6 GB). Live
  decode: chat 52.7, code 53.2 tok/s (3 runs). The order of `--spec-type` does not matter: the n-gram drafters always
  run first (common/speculative.cpp). Prompt times with MTP on are still not measured. (Measured later, dial run base on the same
  setup: new4k 8.45, agent 3.88, agent-replay 7.32, doc16k 2.52, doc60k 120.6 s.)

# n-gram drafter after an unrelated request (Patch B, `patches/0003-fp-ngram-map-prompt-history.patch`), 2026-12-08
On the deployed MTP server, edits ran at 53 tok/s instead of the 77 of the speed runs. `slotprobe.py` pins
decode.py's prompts to a server slot (`id_slot`); the same edit prompt, greedy, same output every time:

| setup | slot history before the edit | tok/s | tokens/step |
|---|---|---|---|
| old live (ngram-map-k, cache 2700) | none | 95.8 | 22.3 |
| old live | code request, 512 tokens generated | 41.9 | 1.03 |
| MTP deploy | none | 80.7 | 32.0 |
| MTP deploy | code request, 512 tokens | 48.9 | 2.96 (MTP only) |
| MTP deploy | chat request, 8 tokens | 74.3 | 32.0 |
| **MTP deploy + Patch B** | **code request, 512 tokens** | **76.7** | **32.0** |
| MTP deploy + Patch B | the same edit again on that slot | 78.3 | 32.0 |

- **Cause** (`common/ngram-map.cpp`, the same in upstream llama.cpp): each slot keeps one n-gram map across
  requests, and `common_ngram_map_begin()` assumed the next prompt continues the previous request. It cleaned up
  only when the new prompt was shorter than the last checked position and otherwise kept `key_map_last_idx`; the
  drafter never indexes or searches below it. So after an unrelated request, the first tokens of the new prompt (up
  to where that request ended; all of it if that request was longer) were invisible, and an edit's copy source is
  exactly there. The 8-token row shows it: a short earlier request leaves the copy source visible.
- **Since v0.4.11** the live server lost the edit speed-up whenever a slot had served something else first (the
  benchmarks ran their edits on fresh slots). How often agent work hits this was not measured; OpenCode's side
  requests (titles, summaries, subagents) share the two slots.
- **Fix** (fork `fp-checkpoints` 251e379): the map keeps the tokens it indexes (the prompt at begin plus the tokens
  draft() sees); begin() takes the prefix the new prompt shares with them and cleans up from there. A continued
  prompt is handled as before. Cost: up to ~0.5 MB per slot and one comparison per request.
- **Checks:** `tests/test-ngram-map.cpp` (unrelated longer / shorter prompt, continued prompt copying from the
  shared part, continued prompt keeping a key's accepted length) fails 2 of 4 on the old code, passes on the fix;
  5 mutants of the fix caught. Fork server tests: test_speculative 11 passed; test_completion 45 passed, the same 2
  failures as before the change (`test_completion_stream_with_openai_library_stops`,
  `test_n_probs_post_backend_sampling`; no drafting involved). Deployed: qwen4-server runs the patched build (the
  previous binary is kept as `/opt/llama/llama-server.before-ngramfix`).

# Flag-only dials from the 7-dial audit (`run-qwen4-dials.sh`, `run-qwen4-dials2.sh`), 2026-12-08 — agent / coding
Seven read-only audit agents (one per dial: MoE cache, speculative decoding, KV / context, weight quant, prompt path,
CPU / system, build / kernels) proposed changes; this run measured the ones that need only flags. One server at a time
on :8081, `-lv 4`; base = the deployed setup (serve-fp-mtp.sh, MoE cache 1500). Survival = the server lives through a
decode, a 61.7k-token prompt (new `scen.py` doc60k: real OpenCode sessions reach ~60k), an edit and a decode.
decode.py median of 3 (tok/s, tokens per target step); client.py prompt medians (s). Data: `runs/pc02/dial*`.

VRAM each change frees alone, at MoE cache 1500 (base 7425 MiB used):

| change | frees | decode tokens/step |
|---|---|---|
| one shared KV pool for both slots, 65,536 tokens (`-kvu -c 65536`) | 1,494 MiB | unchanged |
| shared pool of 98,304 tokens | 446 MiB | unchanged |
| `--spec-draft-n-ubatch 256` (512: 444) | 554 MiB | unchanged |
| draft KV q4_0 (`-ctkd q4_0 -ctvd q4_0`) | 304 MiB | unchanged (2.35 / 2.67) |
| `--n-cpu-moe 40` (MTP experts on the GPU) | does not start at 1500; in a combination it cost ~880 MiB (main compute buffer 599 → 951 MiB, model +528) | — |

Combinations (draft ubatch 256 + draft KV q4_0 + shared pool), MoE cache = largest that survives:

| setup | MoE cache | chat | code | edit | new4k | agent | agent-replay | doc16k | doc60k |
|---|---|---|---|---|---|---|---|---|---|
| base (deployed) | 1500 | 50.0 | 57.9 | 78.0 | 8.45 | 3.88 | 7.32 | 2.52 | 120.6 |
| v64: 64k shared pool | 2996 | 60.6 | 65.8 | 85.8 | 8.50 | 4.61 | 7.37 | 2.61 | 120.1 |
| v96: 96k shared pool | 2024 | 56.1 | 61.0 | 81.1 | 8.78 | 4.27 | 7.39 | 2.55 | 121.7 |
| **v96 + pinned experts (`--load-mode none`)** | 2024 | **60.9** | **63.6** | **123.5** | **6.03** | **2.95** | **5.24** | **2.00** | **86.8** |

On v96 (decode, chat / code / edit): CPU share 0.95: 57.6 / 61.8 / 81.4; 0.97: 58.7 / 60.4 / 80.8;
`GOMP_SPINCOUNT=10000000`: 55.7 / 60.3 / 82.0; `--cpu-range(-batch) 0-11 --cpu-strict 1`: 57.1 / 61.5 / 82.5 — all within
run-to-run noise of 0.9 (56.1 / 61.0 / 81.1). Sampled HumanEval (41 problems, T 0.7, seed 1): greedy drafting 39/41 at
74.9 tok/s, `--spec-draft-sampling probabilistic` 38/41 at 74.4: no gain.

- **The deployed setup survives a 61.7k-token prompt** (120.6 s). Part 1's first sizing passed the 60k prompt and then ran
  out of VRAM on the next edit (a 32-token n-gram draft instantiates a new, larger CUDA graph), so the probe now ends with
  an edit; part 2's sizes passed it.
- **Pinned experts are the largest win:** prompts −24 to −30 % (agent 3.88 → 2.95 s, 60k prompt 121 → 87 s), edits
  +58 %, chat / code +9–22 %. With `--load-mode mmap` the experts are pageable, and every upload goes through a staging
  copy; pinned, they go by DMA. The lazy per-layer embedding table stays mapped (the loader maps lazy tensors whatever the
  load mode). Cost: RAM. With the pinned server up, MemAvailable was 2.1 GB of 31 GB (27.8 GB without it); swap did not
  grow (+1 MiB). Under load the saved-prompt cache (2 GB) and context checkpoints (up to ~2 GB per long session) also
  count against the unit's 26 GiB MemoryMax.
- **A shared KV pool frees the most VRAM** (64k: 1.5 GB → MoE cache 2996 → decode +10–21 %), with an operational cost:
  both slots together get 64k (or 96k); if they exceed it, every active request fails. The 60k prompt's state
  (3,135 MiB) is larger than `--cache-ram 2048`, so it is not saved when its slot is switched out.
- Agent prompts got slower in v64 / v96 without pinning (3.88 → 4.27–4.61 s), likely the draft's 4× more ubatches at
  256 (each uploads the MTP layer's experts); pinned removes it (2.95 s).
- Not worth it: CPU share 0.95 / 0.97, thread spin / pinning, probabilistic drafting, `--n-cpu-moe 40`.
- None of these changes alters what the target model computes (draft-side settings change only acceptance; KV pool and
  pinning change placement). Not yet run: the quality check on the chosen setup (HumanEval 82 greedy, 182 sampled).

# Records: prompts, outputs and research notes (2026-12-08)
- **`transcripts/`** (`transcripts.py`, tests/test_llama_transcripts.py): every PC-02 run as readable Markdown — per run
  family, every call with its numbers (prompt tokens, tokens, tok/s, drafted / accepted, verdict) and each distinct
  output in full, once, with every call that produced it; `transcripts/prompts.md` holds the test prompts (decode.py
  chat / code / edit in full, the client.py scenarios, all HumanEval prompts and the LiveCodeBench test6 questions as
  asked). Rebuild: `python3 -I transcripts.py --humaneval HumanEval.jsonl.gz --lcb test6.jsonl`. The run JSONL files in
  `runs/pc02/` stay the source of truth. Not recorded as text: `slotprobe.py` printed only fingerprints (its edit outputs
  all had sha `148cd89c03ecd176`, the same text as the decode.py edit runs).
- **`audit-2026-12-08/`**: the brief and the seven read-only dial audits (MoE cache, speculative, KV / context, weights,
  prompt path, CPU / system, build / kernels) that the flag-only dial run came from; `sim/classlru.py` replays the MoE
  cache trace through the fork's policy.
- **`quality-research-2026-12-08/`**: the scan of local papers and online sources on keeping or raising quality in every
  dial at the same speed: `report.md` (findings and candidates), `verified.md` (claims checked against the fork and the
  live server), `lanes/` (9 lanes' notes with sources and tiers).

# Quality at the same speed: research summary (`quality-research-2026-12-08/report.md`), 2026-12-08
- The numerics are already near the reference where that is free: Gated DeltaNet state, gates, conv and norms f32
  (FLA-equivalent; the prefill kernel's split-bf16 products are near-f32); flash attention accumulates in f32; the q8_0
  KV cache is Hadamard-rotated, indexer keys included (journal: `init_rotation` buffers); the indexer cache at q8_0 matches
  DeepSeek's FP8 reference; routing is f32. DeltaNet weights: in-proj, beta/alpha and out-proj Q8_0, A / conv1d / dt /
  norm F32. No weight rotation or error compensation exists for GGUF; a code imatrix helps only at ≤ 3 bits.
- **Found and verified:** our fork lacks upstream #33772 — Qwen4 uses the Qwen3-Coder XML tool-call parser, which let an
  empty string argument (an edit with an empty `newString`, i.e. a deletion) swallow the next parameter. And the live
  server samples at temperature 1.0 (top-p 0.95, min-p 0.05) for a client that sends no sampling fields.
- Upstream #33749 (DeltaNet prefill snapshots) does not trigger here (replay mode). Upstream #30815: the ubatch shape
  alone moves KLD by 0.015, so quality comparisons keep `-ub` fixed.
- To measure next: where the q8_0 KV loss sits (main KV vs indexer, K vs V), CPU vs GPU expert numerics, coding sampling
  defaults on the 182 set, the engram table at Q5_1 / Q8_0 (KLD 0.0375 → 0.0358 / 0.0352, but more RAM next to pinned
  experts).

# Tool-call parser fix (upstream #33772 in the fork), 2026-12-08 — agent use
The quality research found that Qwen4's tool calls go through llama.cpp's Qwen3-Coder XML parser and that our fork
lacked upstream #33772 (merged 2026-12-07): an empty string argument written as `<parameter=newString>\n</parameter>`
swallowed the next parameter. `toolcall_probe.py` sends OpenCode-style `edit` calls to the live server (greedy, thinking
off) and checks the parsed arguments. Outputs: `transcripts/toolcall.md`, data `runs/pc02/toolcall-*.jsonl`.

| case | old parser | fixed parser |
|---|---|---|
| OpenCode's edit schema (filePath, oldString, newString, replaceAll): delete every `import os`, empty newString, replaceAll true | **6 / 10 correct** | **10 / 10** |
| simple edit (filename, newString, oldString): delete `import os` | 10 / 10 | 8 / 8 |
| replace a call | 2 / 2 | 2 / 2 |

- The 4 wrong old-parser answers came back as `newString = "</parameter>\n<parameter=replaceAll>\nTrue"` with
  `replaceAll` missing — OpenCode would have written that text into the file instead of deleting the line. The bug
  needs an empty string argument followed by another argument; the simple schema put newString last and never hit it.
- Fork change: `common/parsers/qwen3-coder.cpp` from #33772 plus its `tests/test-chat.cpp` case; the case failed on the
  old parser ("Actual:" empty) and the whole test-chat suite passes with the fix. Speed unchanged (code 55.0, edit 77.0
  tok/s, edit output identical). qwen4-server runs the fixed build; the previous binary is
  `/opt/llama/llama-server.before-parserfix`.
- Not taken: #33884 (jinja comparison of mismatched types) — every comparison in Qwen4's template is guarded by
  `is not none`, so it cannot change this template's output.

# A/B/C/D: yesterday's start, last night, this morning, candidate (`run-qwen4-abcd.sh`), 2026-12-08 — agent / coding
Owner: "which one to run". Four setups, each on a fresh server, greedy, thinking off, 768 tokens. Coding: HumanEval
every 4th problem (41), run in the locked-down unit. Maths: GSM8K test every 26th problem (51, `math_eval.py`; the
answer is the number after the last "Answer:"). Agent: OpenCode-schema deletion edit x6, simple delete x2
(`toolcall_probe.py`). Speed: `decode.py` chat/code/edit x3, `client.py` new4k/agent/agent-replay x5. Swap was watched:
1102 MiB at the start, 1104 at the end. Prompts: `transcripts/prompts.md`; every answer: `transcripts/abcd.md`;
data `runs/pc02/abcd-*`, log `runs/pc02/abcd.result`; table by `abcd_summary.py`.

All four share `-ngl 99 --cpu-moe -np 2 -fa on --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12`.

| | A: yesterday's start | B: last night | C: this morning | D: candidate |
|---|---|---|---|---|
| binary | stock `build/` | fork, Patches A + A2 (`llama-server.before-ngramfix`) | fork, Patches A, A2, B, C (`build-fp/`) | same as C |
| model file | UD-Q4_K_XL | same | UD-Q4_K_XL-mtp1207 | same as C |
| context | `-c 131072` (64k per slot) | same | same | `-kvu -c 98304` (one 96k pool) |
| KV | f16 | q8_0 | q8_0 | q8_0 |
| batch | `-ub 512` | `-b 2048 -ub 1024` | same | same |
| MoE cache | 1300 MiB, no CPU share | 2700 MiB, `--moe-cache-cpu-share 0.9` | 1500, 0.9 | 2024, 0.9 |
| drafting | none | `ngram-map-k` | `draft-mtp,ngram-map-k`, n-max 2, draft KV q8_0 | same, draft KV q4_0, `--spec-draft-n-ubatch 256` |
| experts | mmap | mmap | mmap | pinned (`--load-mode none`) |
| prompt cache | default | `--cache-ram 2048`, checkpoints every 2048, junction 512 | same | `--cache-ram 1024 -ctxcp 8`, every 2048, junction 512 |

| | A | B | C | D |
|---|---|---|---|---|
| **Coding**: HumanEval pass | 38 / 41 | 38 / 41 | 38 / 41 | 37 / 41 |
| **Maths**: GSM8K pass | 46 / 51 | 23 / 26 (crashed) | 46 / 51 | 47 / 51 |
| **Agent**: OpenCode deletion edit | 6 / 6 | not run | 6 / 6 | 6 / 6 |
| **Agent**: simple delete edit | 2 / 2 | not run | 2 / 2 | 2 / 2 |
| decode chat / code / edit tok/s | 30.0 / 28.9 / 25.8 | 50.5 / 50.3 / 89.2 | 50.5 / 53.4 / 78.9 | 55.2 / 59.6 / 122.8 |
| HumanEval / GSM8K answer tok/s | 23.5 / 24.4 | 49.2 / 49.0 | 69.0 / 57.3 | 87.2 / 62.2 |
| seconds per HumanEval answer | 10.45 | 5.14 | 4.00 | 3.04 |
| tokens per HumanEval / GSM8K answer | 194 / 245 | 194 / 159 (26) | 193 / 194 | 196 / 219 |
| prompt new4k / agent / agent-replay s | 12.6 / 8.25 / 11.1 | 8.05 / 4.27 / 6.68 | 9.84 / 5.38 / 7.55 | 6.08 / 3.06 / 7.50 |
| RAM available after the run | 18.7 GB | 27.4 GB | 24.1 GB | 3.7 GB |

- Quality is the same. A, B and C gave the same verdict on every HumanEval task and A and C on every GSM8K problem.
  C and D differ on two of 92: D fixed gsm8k/494 (C added numbers not in the problem, 53 vs 21) and failed
  HumanEval/140 (`re.sub(r' {1,2}', '_', ...)` turns two spaces into one underscore). Both are greedy-path flips, not
  a loss; 3 HumanEval tasks (108, 120, 132) fail on every setup.
- B crashed: CUDA out of memory in `cudaGraphInstantiate` on GSM8K problem 27 (MoE cache 2700 left too little VRAM
  for a new graph), so its maths stopped at 26 and its tool-call probes did not run. Last night's setup was not safe.
- D is the fastest: vs C, answers +26 % (HumanEval 87 vs 69 tok/s), edits +56 %, agent prompts -43 %; agent-replay
  is the same. Its cost: ~3.7 GB RAM left (pinned experts), and both slots share 96k tokens.

## Deployed: D behind a survival probe (`deploy-qwen4-d.sh`, `serve-fp-mtp96.sh`), 2026-12-08 11:41
Owner: "Probe D, then deploy". `serve-fp-mtp96.sh` is D's exact flag set on :8080. The deploy script started it as
qwen4-server and ran, twice: a code decode, a 61,698-token prompt, then an edit + code decode (the step that ran out
of VRAM before); it would have gone back to C if the server died or swap grew. Data `runs/pc02/deploy-d*`.

| round | 60k prompt | edit after it | code after it | VRAM | RAM available | swap |
|---|---|---|---|---|---|---|
| 1 | 86.5 s | 121.4 tok/s | 68.9 tok/s | 7653 MiB | 4.2 GB | 1102 MiB |
| 2 | 85.5 s | 114.3 tok/s | 57.3 tok/s | 7653 MiB | 3.9 GB | 1102 MiB |

qwen4-server now runs D. C's unit is `/opt/llama/qwen4-server.unit-before-d.txt`; roll back with
`serve-fp-mtp.sh <mtp1207 file> --moe-cache-mib 1500`.

# qwen4-server modes: `fast` and `lean` (`qwen4-mode`), 2026-12-08
(A record of the first two modes at 2 slots; superseded the same day by the three modes and slot counts below.)
Owner: "add C as other mode, name them properly". Two launch scripts with the model path built in, and one switch:

| mode | script | is | RAM free | use it when |
|---|---|---|---|---|
| `fast` | `/opt/llama/qwen4-fast.sh` | setup D: pinned experts, one 96k pool for both slots, draft KV q4_0, draft ubatch 256, MoE cache 2024 | ~3.7 GB | PC-02 is mainly the model server |
| `lean` | `/opt/llama/qwen4-lean.sh` | setup C: experts through the page cache (mmap), 64k per slot, draft KV q8_0, MoE cache 1500 | ~24 GB (page cache the kernel can take back; expert reads then go to the SSD) | other big jobs run on PC-02 |

Quality is the same (A/B/C/D eval above); vs lean, fast answers +26 %, edits +56 %, agent prompts -43 %.

- `qwen4-mode fast|lean` stops qwen4-server, starts it with the mode's script under the same limits (MemoryMax 26 GiB,
  no swap), waits until it answers (lean ~1 min, fast 3–5 min while the experts load into RAM), saves the unit to
  `/opt/llama/qwen4-server.unit.txt` and prints mode, RAM, VRAM and swap. `qwen4-mode status` only prints. First real
  use: the slot run's restore at 12:05 brought qwen4-server back in `fast` (healthy, RAM available 5.7 GB, VRAM 7469 MiB). The server
  is down while it switches. Extra args to a mode script are appended (a later scalar flag wins).
- The unit before the modes is `/opt/llama/qwen4-server.unit-before-modes.txt` (D through `serve-fp-mtp96.sh`, same
  flags as `fast`); `serve-fp-mtp.sh` and `serve-fp-mtp96.sh` stay for the records above.
- `tests/test_llama_modes.py` reads `run-qwen4-abcd.sh` and checks that `fast` runs exactly setup D's and `lean`
  exactly setup C's binary, model file and flags (port aside); it failed on a changed MoE cache and a changed draft KV
  type.

# Session notes not recorded before (transcript audit, 2026-12-08)
A read-only audit of this session's transcript against these records found answers and facts that were only said in
chat. Each was checked against the transcript before it went in here.

**What the speed-up cost** (owner: "from 25ish to 76 tok/s, at what cost?"):
- 76 tok/s is edits (copying text the model has seen). Chat and new code went ~27 → ~54 tok/s (2×), HumanEval answers
  20.6 → 60.0 tok/s at that point.
- q8_0 KV: KLD 0.0118 vs f16 KV, top token changes at 2.8 % of positions; not visible in the code tests.
- CPU share 0.9: all 12 threads decode with the GPU, so more power and heat (not measured); other work on PC-02 competes
  for the CPU, and greedy output can differ slightly between identical runs.
- MTP: its ~1200 MiB comes out of the MoE cache (alone -11–14 %), edits 84 → 77 tok/s; the live MoE cache hit rate is
  40.4 % at 1500 MiB with MTP (audit `build-kernels.md`), against ~71 % at 2700 MiB before MTP.
- RAM: before the modes the server peaked at 27.3–27.5 GB of its 27.9 GB limit (that counts droppable file pages).
- Upkeep: a llama.cpp fork with Patches A, A2, B, C to re-apply and re-test on every upstream update.
- Detection limit: HumanEval 82 greedy and the 182-problem sampled set catch a drop of about 5 problems or more.
- Never tested: decode over 16k context with MTP, two users at once, a full OpenCode session start to finish.

**Gated DeltaNet quality** (owner: "not faster but more quality"): it already runs near full precision (f32 state,
near-f32 prompt kernel, Q8_0 `attn_qkv_gate` / `ssm_out`). Moving those two to BF16 would cost ~900 MiB VRAM (about
-10 % decode) for a KLD gain of ~0.001–0.002: not worth it. The larger levers are elsewhere: the 4–5-bit experts (whole
file KLD ~0.0375), the q8_0 KV (it also feeds the lightning indexer), the Q8 embedding table (KLD 0.0375 → 0.0352, a
21.8 GB download), and thinking mode, which every run here had off. Proposed, not run: `llama-perplexity
--kl-divergence` per KV variant (f16, f16 K + q8_0 V, q8_0 K + f16 V) to see where the loss comes from.

**The 7-dial audit's ranked list** (`audit-2026-12-08/`) and what became of it: shared KV pool, draft ubatch 256, draft
KV q4_0 and pinned experts were measured and are in `fast`; CPU share 0.95/0.97, thread spin/pinning and
probabilistic drafting were measured and gave nothing; `--n-cpu-moe 40` did not start ("failed to create MTP
context"). Not run: cherry-pick of upstream PR #29308 (CPU threading, still open upstream), rebase onto upstream.
Held back (output changes, downloads or system changes): V cache q4_0, ISTA-DASLab 3-bit experts (15.5 GB, no published
KLD, our own Q3 test lost on LiveCodeBench), dense layers Q6, Q8 embedding table; RAM overclock rejected (silent memory
errors). Two audit claims were wrong and carry a correction note at the top of their reports: `build-kernels.md`
(lazy mode does not need mmap) and `prompt-path.md` (the 1.94× prefill figure is not from PR #33612, which is
Windows-only).

**RAM safeguards proposed for `fast`, not applied** (OS changes, owner's decision): cap ZFS ARC at 1 GiB (`c_max` is
4 GiB; other services' traffic can take it), move the 929 MB `/tmp/cudadebs` (tmpfs, i.e. RAM) to the
Trash, drop the 1 GiB crashkernel reservation if kdump is not wanted. `fast` runs with only the server-side ones
(`--cache-ram 1024 -ctxcp 8`) and ~3.7 GB available.

**Why 2 slots** (`-np 2`): never measured; it came with the first qwen4-server setup. OpenCode's main agent plus its
side requests (titles, summaries, subagents) need a second slot so the side requests do not queue behind a long
answer. Measured in the slots section below.

**Flags:** `--spec-type` appends to a list rather than replacing it, so a setup with other drafters is a full copy of
the launch script (`serve-fp-mtp.sh`, `qwen4-fast.sh`, `qwen4-lean.sh`), not `serve-fp.sh` plus arguments. Scalar
flags (`-np`, `-c`, `--moe-cache-mib`) take the last value given.

**Unsloth's MTP head files:** besides the new shard (same size as ours to the byte, so the same quant types), Unsloth
publishes separate heads, `mtp-Qwen4-35B-A3B-Q5_K.gguf` (1.69 GB) and a Q8_0 (2.0 GB), larger than the 566 MiB head
because they carry their own embedding and output; loaded with `-md` they would cost VRAM. Their `graft_mtp.py` needs
`huggingface_hub` and downloads over one connection. We used the new shard (v0.4.17).

**The "middle option"** (D without pinning, `v96` in the dial table) against C: decode +5–14 %, but agent prompts
slower (4.27 vs 3.88 s) and the 96k shared-pool limit; not worth it against either mode.

**Units and rollback files on PC-02** (`/opt/llama/`): `qwen4-server.unit-before-fp.txt` (yesterday's start, setup A),
`-before-mtp.txt` (last night, B), `-before-q3.txt`, `-before-q4.txt`, `-before-d.txt` (C), `-before-modes.txt` (D via
`serve-fp-mtp96.sh`); `qwen4-server.unit.txt` is the live one (`qwen4-mode` rewrites it). Binaries:
`llama-server.before-ngramfix` (A + A2), `llama-server.before-parserfix` (A, A2, B). Any unit is restarted with
`systemd-run --unit qwen4-server -p MemoryMax=27917287424 -p MemorySwapMax=0 <its ExecStart>`.

**PC-02 operations:** the machine dual-boots Linux (used here) and Windows.
`python3-numpy` 2.3.5 was installed from Ubuntu's package (owner-approved) for `gguf_diff.py`. `gio trash` refuses
`/tmp`, so scratch files there are moved into `~/.local/share/Trash/files` with a `.trashinfo` record. About 1.1 GB sits
in swap from before these runs; qwen4-server cannot swap (`MemorySwapMax=0`), and the runs check that swap does not grow.

# More slots? `fast` and `lean` at 2, 3, 4 and 6 slots (`run-qwen4-slots.sh`, `conc.py`), 2026-12-08 — agent use
Owner: "test both for 3, 4, 6 slots, with safety kill switch". One server at a time on :8081, qwen4-server down for the
run and restarted in `fast` by `qwen4-mode fast` at the end. Per setup: `conc.py` sends k requests at once (k = 1, 2,
N; 6 also 4), request i using decode.py's `code`, `edit`, `chat` in turn, greedy, 512 tokens, 2 reps; then the busy
survival probe: a 61.7k-token prompt while the other N-1 slots decode, then an edit + code decode. Kill switch every
2 s: stop the server if swap grows > 64 MiB, RAM available < 1 GiB, GPU >= 87 C or `runs/slots.STOP` exists; the unit
has MemoryMax 26 GiB, no swap, RuntimeMaxSec 2400. It did not fire. Data `runs/pc02/slots*`, answers `transcripts/slots.md`.

- `lean-2` is the `lean` mode. `lean-3/4/6` are `lean` with `fast`'s KV and draft settings (`-kvu -c 98304
  --spec-draft-n-ubatch 256 -ctkd q4_0 -ctvd q4_0`, MoE cache 2024), i.e. `fast` without pinning: split per slot,
  131072 / N leaves < 44k per slot, too small for a 60k OpenCode session, and one 128k pool did not start (attempt 1,
  `runs/pc02/slots-attempt1.result`: the MTP context's compute buffer, 993 MiB at draft ubatch 1024 (server log at the time, not kept in `runs/`), did not fit at
  MoE cache 1500 or 1200; attempt 1's concurrency client also failed to import `decode`, fixed in `conc.py`).
- `fast-N` is `qwen4-fast.sh -np N` (one 96k pool for all slots).

Total tok/s (all tokens of a batch over its wall time) and per-request tok/s, warm rep (the first rep of each k is
10–25 % slower: cold prompt cache). Per-request speeds mix code, edit and chat requests:

| setup | MoE cache | 1 request | 2 at once: total / slower one | 3 at once: total / each | 4 at once: total / each | survives busy 60k | lowest RAM free | peak VRAM |
|---|---|---|---|---|---|---|---|---|
| lean-2 | 1500 | 56.8 | 61.2 / 31.0 | — | — | yes (60k in 122 s) | 24.1 GB | 7621 MiB |
| lean-3 | 2024 | 58.2 | 65.8 / 33.5 | 63.1 / 22.6 | — | yes (142 s) | 23.3 GB | 7697 MiB |
| lean-4 | 2024 | 58.0 | 65.8 / 33.5 | — | 67.4 / 18.7 | yes (142 s) | 23.1 GB | 7809 MiB |
| lean-6 | 2024 / 1724 | did not start at 2024; at 1724 started at 7803 MiB and ran out of VRAM on the first request | | | | no | | |
| **fast-2** (live) | 2024 | 59.5 | 73.9 / 40.0 | — | — | yes (89 s) | 3.1 GB | 7679 MiB |
| **fast-3** | 2024 | 60.6 | 79.4 / 40.7 | 71.9 / 26.4 | — | yes (97 s) | 3.1 GB | 7739 MiB |
| fast-4 | 2024 | 60.3 | out of VRAM (CUDA) at the first 2-request batch | | | no | | |
| **fast-4** | 1724 | 61.4 | 78.2 / 40.0 | — | 71.4 / 19.6 | yes (98 s) | 2.8 GB | 7537 MiB |
| fast-6 | 2024 / 1724 | did not start: the MTP context's compute buffer (470 MiB, server log at the time, not kept in `runs/`) did not fit | | | | | | |

- **More slots do not add speed; they stop requests from queueing.** The total levels off at ~65 tok/s (`lean`) and
  ~72–79 tok/s (`fast`), so with k requests at once each gets about total / k (4 at once: ~19–20 tok/s each, against
  ~60 alone). Decode is bound by the CPU's expert work, which a batch shares only partly.
- **A long prompt stalls the other slots.** While one slot read the 60k prompt, the other slots' decodes ran at 4–14
  tok/s in total (the prompt's ubatches and the decodes share each step). `fast` read it in 89–98 s, `lean` in 122–142 s.
- **Limits on this 8 GB card:** `fast` fits 3 slots at MoE cache 2024 and 4 slots at 1724 (single-request speed the
  same within noise); 6 slots do not fit in either mode at these settings. `fast`'s RAM low point moves from 3.1 GB
  (2–3 slots) to 2.8 GB (4 slots); swap never grew.
- Candidate for OpenCode with parallel subagents: `fast` at `-np 3` (same flags, MoE cache 2024): a third request
  runs instead of waiting, nothing else changes. Not deployed (owner's decision).

# Three modes: `lean`, `medium`, `fast` (slot count by RAM and VRAM), 2026-12-08 — agent use
Owner: "3 modes, with optimal slot vs RAM usage: lean, medium, fast". Free RAM is set by one switch, pinned experts
(~3 GB free) or experts through the page cache (~23–24 GB free); a slot costs ~0.2–0.5 GB of RAM (its checkpoints)
but VRAM, so each mode takes the most slots that passed the slot test (above) with margin. A RAM level in between
would need a fork change (pin only part of the experts); not done. (Superseded the same day: `medium` now locks the
most used 11 GiB of experts and leaves 13.0–15.6 GiB available, v0.4.23, next section. The `medium` column below is the medium
before that.)

| | `lean` | `medium` | `fast` (live) |
|---|---|---|---|
| script | `qwen4-lean.sh` (setup C) | `qwen4-medium.sh` (slot test `lean-np4`) | `qwen4-fast.sh` (setup D at `-np 3`, slot test `fast-np3`) |
| experts | page cache (mmap) | page cache (mmap) | pinned (`--load-mode none`) |
| slots / context | 2, each its own 64k | 4, one 96k pool | 3, one 96k pool |
| MoE cache | 1500 | 2024 | 2024 |
| draft KV / draft ubatch | q8_0 / 1024 | q4_0 / 256 | q4_0 / 256 |
| RAM free, lowest measured | 24.1 GB | 23.1 GB | 3.1 GB (3.7 GB in the live check) |
| 1 call, tok/s | 56.8 | 58.0 | 60.6 |
| all slots busy: total / each, tok/s | 61 / 31–48 | 67 / 19 | 72 / 26 |
| 60k prompt | 122 s | 142 s | 86–97 s |
| peak VRAM | 7.6 GB | 7.8 GB (tightest) | 7.7 GB |
| use it when | other big jobs on PC-02, long sessions | other jobs on PC-02, parallel subagents | PC-02 mainly the model server |

- `lean` keeps 2 slots: its point is a private 64k per conversation; more slots split that below a 60k session.
- `fast` takes 3, not 4: 4 slots needs MoE cache 1724 and leaves 2.8 GB RAM, and RAM is `fast`'s limit.
- Quality is the same in all three: they change where data lives and how drafts are made, not what the model computes
  (A/B/C/D eval: C and D equal; medium differs from D only in pinning).
- Slots and calls: a slot is one call (one model answer) in progress. One OpenCode task makes its calls one after
  another and uses one slot at a time; calls at the same time come from parallel subagents, OpenCode's title and
  summary calls, or a second session. More calls than slots wait in a queue (they do not fail). The total speed is
  shared, so k calls at once each get about total / k. A slot also keeps its conversation's cache: more active
  tasks than slots push each other's caches out and long prompts are read again (the saved-prompt cache softens it).
  In `medium` and `fast` all slots share one 96k pool: if the conversations in progress together exceed it, the
  active calls fail; in `lean` each slot has its own 64k.
- `qwen4-mode fast|medium|lean|status` switches. `tests/test_llama_modes.py` checks lean = setup C, fast = setup D
  with `-np 3`, medium = setup D with `-np 4 --load-mode mmap`; it failed on the old 2-slot fast and on medium at 3.
- Deployed `fast` at 3 slots at 12:46 and checked live (`check-qwen4-live.sh`, `runs/pc02/live-check*`): two rounds of
  a 61.7k-token prompt then an edit + code decode, 60k in 86.4 / 87.2 s, edit 121.6 / 113.7, code 64.7 / 56.5 tok/s,
  VRAM 7711 MiB, RAM available down to 3.7 GB, swap unchanged. Rollback: `/opt/llama/qwen4-fast.before-np3.sh`
  (2 slots), unit `/opt/llama/qwen4-server.unit-before-np3.txt`.

# `medium` with 10–15 GB free: the most used experts locked in RAM (`expert_lock.py`, `run-qwen4-medium.sh`), 2026-12-08 — agent use
Owner: "make the medium free RAM about 10~15GB, so it's a true mix of lean and fast" ("Go, test it"; "Yes, retest
lock11"). Pinning is all or nothing in llama-server (`--load-mode none` copies all 20.4 GiB of experts into RAM,
`mmap` leaves them in the page cache, where they count as free). `expert_lock.py` sits between the two without a fork
change: it maps the model file and `mlock()`s the byte ranges of the most used (layer, expert) pairs (each expert is
one contiguous slice of its layer's three expert tensors), so those pages stay in the page cache the server's own
mapping reads. The pairs are ranked by their decode uses in the MoE cache trace (`runs/pc02/moe-trace.bin`, agent /
coding decode; in-sample for the decode tests here): 8 GiB holds 84 % of the decode uses, 11 GiB 93 %, 14 GiB 98 %
(`runs/pc02/lock-pairs-*.json`). Per config: page cache dropped, fresh server, `conc.py` k = 1, 2, 4 (2 reps, the
warm rep below), the slot test's busy probe (61.7k-token prompt while 3 slots decode), then **pressure**: a second
program takes the RAM that shows as free, down to 4 GiB available, and the server answers a code + an edit decode and
a 4.3k-token prompt. Kill switch as in the slot test (never fired). `runs/pc02/medium*.result`, `medium*-*.jsonl`.

| | lock0 (medium before) | lock8 | lock11, first runs | lock11, direct I/O off |
|---|---|---|---|---|
| locked | — | 8.0 GiB | 11.0 GiB | 11.0 GiB |
| RAM available at start / lowest | 26.4 / 23.8 GiB | 18.5 / 16.2 GiB | 15.5 GiB / — | 15.6 / 13.0 GiB |
| 1 call, tok/s | 56.1 | 57.8 | 12.1 | 58.0 |
| 2 at once, total | 65.7 | 66.0 | 6.4 | 66.3 |
| 4 at once, total | 60.6 | 63.4 | 7.6 | 58.0 (own unit 64.5) |
| busy 60k prompt | 150 s (3.0 GiB read) | 146 s (2.0 GiB) | > 1200 s (613 GiB read), died | 142 s (2.0 GiB) |
| pressure: code / edit, tok/s | 2.2 / 2.2 (182 GiB read) | 8.5 / 5.3 (52 GiB) | — | 19.3 / 15.8 (16 GiB) |
| pressure: 4.3k prompt | 226 s (97 GiB read) | 151 s (54 GiB) | — | 101 s (32 GiB) |

- **Idle, the lock adds nothing**: with the RAM unused the page cache already holds every expert (lock0 = lock8 =
  lock11 within noise). `fast`'s lead on long prompts (86–98 s vs 139–150 s) is not SSD reads (2–3 GiB per 60k prompt
  here) but how its experts are held; the lock does not copy that.
- **When the free RAM is really used, the lock is what keeps the server usable**: the medium before fell to 2 tok/s
  and read 182 GiB from the SSD for two 512-token answers; with 11 GiB locked it gives 16–19 tok/s.
- **Why lock11 first collapsed (runs `medium` lock11 and `medium2`):** the fork's MoE cache switches its uploads to
  direct I/O (reads from the SSD past the page cache) when the mmap'd experts are more than 1.2x the memory available
  at start (`src/llama-moe-cache.cpp`, `LLAMA_MOE_CACHE_DIRECT_IO`). Locked pages are not available: with 11 GiB locked,
  15.5 GiB was available when the server answered (15884 MiB, `medium.result`; the fork reads it during load),
  1.2 x 15.5 = 18.6 < 20.4 GiB, so every upload re-read the SSD (613 GiB in 20 min). lock8 left 18.5 GiB (18979 MiB;
  1.2 x 18.5 = 22.2 > 20.4) and stayed on the page cache. The 26 GiB unit cap was not the cause: in `medium2` the
  locker ran in its own unit, the server peaked at 15 GiB and collapsed the same way. `qwen4-medium.sh` sets `LLAMA_MOE_CACHE_DIRECT_IO=0`.
- The locker in the server's unit (`lock11in`) and in its own unit (`lock11own`) measured the same; `medium` runs it
  in the server's unit (one unit; stopping it unlocks). The server unit then sits at its 26 GiB cap (the locked pages
  count against it), as every config did: 26165 of 26624 MiB in `lock11in` (98 %). The page cache in it can be
  reclaimed; the locked 11 GiB and the server's own memory cannot, so a much larger load than measured here (more
  checkpoints, a larger saved-prompt cache) would push the unit toward its cap.
- The kernel's `Mlocked` counter shows less than `expert_lock.py` reports locked (lock11: 10992 of 11293 MiB, lock8:
  7932 of 8220 MiB, ~3 % less in both); not explained here.
- Deployed as `medium` (v0.4.23): `qwen4-medium.sh` locks `/opt/llama/qwen4-medium-lock.json` (= `lock-pairs-11.json`)
  before it starts the server; `qwen4-mode` starts every mode with `LimitMEMLOCK=infinity`. Rollback:
  `/opt/llama/qwen4-medium.before-lock.sh`, `/opt/llama/qwen4-mode.before-lock`. `tests/test_llama_modes.py` also
  checks that medium locks the file it serves with direct I/O off and that `qwen4-mode` lets it lock; each check failed
  on a mutant. `tests/test_llama_expert_lock.py`: pick, byte ranges, decode counts and the lock itself.
- Live check through `qwen4-mode medium` (19:17–19:24, `check-qwen4-live.sh medium-lock`, `runs/pc02/live-check*`):
  unit with `LimitMEMLOCK=infinity`, 11.0 GiB locked in 34 s, RAM available 15.6 GiB (15976 MiB) at start and
  14.0 GiB (14387 MiB) at the lowest; two rounds of a 61.7k-token prompt then an edit + code decode: 60k in 123.6 / 130.1 s, edit 79.7 / 74.6,
  code 61.2 / 51.8 tok/s, VRAM 7781 MiB, swap unchanged. qwen4-server was then switched back to `fast`.
- `runs/pc02/medium.result`'s lock11 start line shows lock8's lock line (4113 pairs): that run's script took the first
  "expert lock:" line of the unit's journal; later runs take the last one since the start. Its `mlocked 10993 MiB` is
  lock11's.
- Since v0.4.26 `qwen4-medium.sh` reads the locker's one ready line through a pipe (no ready file) and logs it to the
  unit's journal. Checked through `qwen4-mode medium`: 11.0 GiB locked in 31.8 s, `llama-server` the unit's main
  process with the locker beside it, one edit decode 77.9 tok/s (`runs/pc02/medium-pipe-check.jsonl`), back to `fast`.
- The "lowest" RAM figures (here and in the slot test) are the run's own log lines ("lowest RAM available ... MiB" in
  `medium*.result`, `slots.result`), computed from the watcher's samples at the time. The scripts then emptied the
  watch file at each config start, so `medium*.watch` and `slots.watch` keep only each run's last config (for
  `medium3`, `lock11own` including its pressure phase); they cannot reproduce the other configs' minimum. Since v0.4.25
  the watch file keeps every config, tagged.
- Units: the RAM and SSD figures in this section are GiB (the run files record MiB); earlier sections write MiB / 1000
  as "GB".

## Models on the Sabrent NVMe: `medium` under RAM pressure, EVO vs Sabrent (`run-qwen4-medium.sh medium5`), 2026-12-09

Owner: "keep using qwen4, but investigate why it behave that way, then fix it" (lean / medium slow down a lot once
another program takes the free RAM), then "copy everything from EVO, we use Sabrent as AI model Staging drive from now
on". Cause found first: with the free RAM taken, each token re-reads the experts it misses from the SSD, so the
speed is the SSD's read rate divided by the bytes missed per token (182 GiB for two 512-token answers with nothing
locked). The models were on the Samsung 860 EVO (SATA). The Sabrent Rocket 1 TB (Phison E12, PCIe 3.0 x4 link,
4 % worn, no media errors) went into PC-02, was formatted ext4 and mounted at `<pc>/Sabrent` (`nofail` in
`/etc/fstab`, `/etc/fstab.before-sabrent` kept); all of `<pc>/EVO/AI Staging` (146 GiB) was copied to it and
compared by checksum (`rsync --checksum`, no difference). The EVO keeps its copy. `qwen4-fast.sh`, `qwen4-lean.sh`
and `qwen4-medium.sh` (and the deployed download / quantize scripts) now point at the Sabrent; deployed copies before the
change: `/opt/llama/*.before-sabrent.sh`.

Random reads from the model file (`ssdread.py`: O_DIRECT, 6 s per line; `runs/pc02/ssdread-{evo,sabrent}.txt`), MiB/s:

| read size x threads | EVO (SATA) | Sabrent (NVMe) |
|---|---|---|
| 2 MiB x 1 / 4 / 16 | 498 / 536 / 540 | 2221 / 2986 / 2977 |
| 128 KiB x 12 | 497 | 2382 |
| 4 KiB x 1 / 12 / 64 | 34 / 227 / 247 | 44 / 426 / 554 |

The same medium pressure test as above (`run-qwen4-medium.sh`, configs lock0 / lock8 / lock11, direct I/O off), with
the model on the Sabrent. EVO columns: `medium` (lock0, lock8; their start left more than 1.2x the experts available,
so the MoE cache stayed on the page cache) and `medium3` (`lock11in`). Warm rep for `conc.py`; GiB.

| | lock0 EVO | lock0 Sabrent | lock8 EVO | lock8 Sabrent | lock11 EVO | lock11 Sabrent |
|---|---|---|---|---|---|---|
| 1 call / 2 at once / 4 at once, tok/s | 56.1 / 65.7 / 60.6 | 58.2 / 66.3 / 63.6 | 57.8 / 66.0 / 63.4 | 58.5 / 66.5 / 60.5 | 58.0 / 66.3 / 58.0 | 58.0 / 66.4 / 62.3 |
| busy 60k prompt | 150 s | 136 s (2.5 read) | 146 s | 139 s (2.1) | 142 s | 138 s (2.0) |
| **pressure: code / edit, tok/s** | 2.2 / 2.2 | **5.4 / 4.4** | 8.5 / 5.3 | **22.0 / 10.1** | 19.3 / 15.8 | **33.3 / 25.4** |
| read in that phase / rate | 182 GiB / 394 MiB/s | 189 GiB / 891 MiB/s | 52 GiB / 332 MiB/s | 45 GiB / 605 MiB/s | 16 GiB / 272 MiB/s | 14 GiB / 398 MiB/s |
| **pressure: 4.3k prompt** (total) | 226 s | **101 s** (97 read) | 151 s | **71 s** (52) | 101 s | **56 s** (32) |
| RAM available at start / lowest | 26.4 / 23.8 | 28.3 / 25.6 | 18.5 / 16.2 | 20.4 / 17.9 | 15.6 / 13.0 | 17.4 / 14.9 |

- **Under RAM pressure the Sabrent is 1.6-2.6x faster** (lock0 2.2 -> 5.4 tok/s, lock8 8.5 -> 22.0, lock11 19.3 ->
  33.3 on code; the 4.3k prompt 2.2x, 2.1x and 1.8x faster; its total seconds from `medium*-press.jsonl`). With the
  RAM free the experts are served from the page cache: 1-4 calls within noise of the EVO, the busy 60k prompt 3-9 %
  faster (136-139 s vs 142-150 s).
- **The drive is no longer the limit; the fork's read path is.** The Sabrent reads 2 MiB blocks at ~2.9 GiB/s, but
  under pressure the server read at 0.4-0.9 GiB/s (lock0: 891 MiB/s), under a third of that. (The 4 KiB rows come
  from Python threads, 6 s each, and may understate the drive's small-read rate.) The experts are faulted in through the mmap a page (plus whatever readahead allows) at a time
  (`POSIX_MADV_RANDOM` on the lazy ranges, `src/llama-mmap.cpp`); reading each missing expert slice (~2 MiB) in one
  request could raise lock0 toward the 2 MiB rate. Not done yet.
- A cold start reads 23 GiB of the model in 21 s (lock0; ~1.1 GiB/s); with a lock, 39-41 s (the locker reads its
  pages first).
- The RAM-available rows are higher than in the EVO runs because PC-02 had just been rebooted to fit the drive (less
  held by other programs), not because of the drive.
- First attempt `medium4` (same script): the kill switch fired as the pressure phase started, swap grew from 0 to
  89 MiB (limit +64 MiB). PC-02 had just booted with nothing in swap; when the hog took the RAM the kernel moved idle
  pages of other programs to swap (the server's unit has no swap). The EVO runs started with 1.1 GiB already in swap.
  `medium5` started with those pages already out (83 MiB) and the kill switch unchanged; it never fired.
  `runs/pc02/medium4*`, `medium5*`.
- Adding the NVMe renamed the SATA disks (the EVO is now `sde`, `sda` the system disk). `run-qwen4-medium.sh` now
  takes the model file from `qwen4-medium.sh` (`qwen4-lite.sh` since v0.4.29) and counts the SSD reads on the disk that holds it; the older scripts
  that read `/sys/block/sda` or `--disk sda` counted the EVO when they ran. PC-02's address on the Mac's shared network changed at this boot (same host key).
- `tests/test_llama_modes.py` compares a mode's model by its path below "AI Staging" (the drive is not part of a
  setup), checks that every mode serves from the Sabrent, and that the pressure run measures the file medium serves on
  that file's own disk; each check failed on a mutant (mode back on the EVO, another model file, the run on a fixed
  EVO path, on `sda`, on a fixed disk name).

## Modes now `fast` and `lite` (v0.4.29), 2026-12-09

Owner: "remove the lean, and rename medium to be 'lite', lite only off load to the SSD while ram is not enough".
`lite` is the `medium` above, renamed (`qwen4-lite.sh`, lock list `/opt/llama/qwen4-lite-lock.json` =
`lock-pairs-11.json`). It already behaves as asked: with the RAM free every expert stays in the page cache and the SSD
is hardly read; when another program needs the RAM the kernel drops the unlocked experts and they are re-read from the
SSD, while the locked 11 GiB never leave RAM (on the Sabrent: code 33 / edit 25 tok/s under pressure, `medium5`
above). `lean` is removed: `qwen4-mode` takes `fast | lite | status` and refuses `lean` and `medium` (exit 2);
`/opt/llama/qwen4-lean.sh` and `qwen4-medium.sh` went to the Trash, rollback `/opt/llama/qwen4-mode.before-lite`.
The earlier sections keep the names `medium` and `lean` as the record of what ran; `run-qwen4-medium.sh` keeps its
name and now starts `qwen4-lite.sh`; `run-qwen4-slots.sh` notes that its lean configs need `qwen4-lean.sh` from v0.4.28.
Live check through `qwen4-mode lite`: up in 43 s, 11.0 GiB locked (5658 pairs, 14.4 s), RAM available 17.6 GiB
(18024 MiB), one 200-token answer at 52.3 tok/s; then back to `fast` (`runs/pc02/lite-live-check.txt`). `tests/test_llama_modes.py` checks that
`qwen4-mode` offers exactly fast and lite (usage, accepted modes and status agree) and that each has its script; it
failed on the old switch, on lean accepted again, on status naming medium and on a missing lite script.
Branch audit round 1 (v0.4.30): a kill switch firing during the busy 60k probe now ends the medium/lite run as a kill;
before, `run-qwen4-medium.sh` ended only that config and the next config's start moved the kill file aside (no
recorded run hit it: `medium4`'s kill came in the pressure phase, which already ended the run).
`tests/test_llama_killswitch.py` runs both run scripts' `run()` with the server and clients stood in for: a server lost
in the busy probe ends the run when the kill switch fired and only the config when it died by itself; the medium case
failed before the fix.

## Patch D: read the missed experts ahead (`MADV_WILLNEED`) — no gain, slower with the RAM free; not used, 2026-12-09

Owner: "Read-path patch next" (proposal: tell the kernel, right after the MoE cache plans a layer, which byte ranges of
the missed experts the CPU and the uploads are about to read, so it reads them in large background requests instead of
one 4 KiB fault at a time). Patch D (`patches/0005-fp-moe-cache-willneed.patch`, fork commit `8687728`):
`LLAMA_MOE_CACHE_WILLNEED=1` calls `llama_prefetch` (`madvise(MADV_WILLNEED)`) over the gate / up / down slices of every
expert a lookup misses; default off. Built into `build-fp-d` (the live `build-fp` binary was not rebuilt). A/B with that
one binary, off and on per config (`run-qwen4-medium.sh` with `LITE=~/fp-bench/qwen4-lite-d.sh`, the config's 4th field
the environment), the same pressure test as above, models on the Sabrent. `runs/pc02/readpath1*` (lock0 off; lock0 on
was ended by the kill switch, see below), `readpath2*` (lock0 on, lock11 off, lock11 on).

| | lock0 off | lock0 **on** | lock11 off | lock11 **on** |
|---|---|---|---|---|
| RAM free: 1 / 2 / 4 calls, tok/s | 58.2 / 66.6 / 64.7 | **50.8 / 59.9 / 55.9** (readpath1: 50.7 / 59.6 / 56.0) | 55.9 / 63.9 / 62.0 | **50.3 / 60.0 / 57.3** |
| busy 60k prompt | 146 s | 144 s (readpath1: 147 s) | 157 s | 145 s |
| pressure: code / edit, tok/s | 5.4 / 4.0 | 6.1 / 4.1 | 29.3 / 21.8 | 27.0 / 21.5 |
| pressure: code + edit phase, read / rate | 226 s, 185 GiB, 840 MiB/s | 215 s, 167 GiB, 795 MiB/s | 43 s, 16 GiB, 391 MiB/s | 44 s, 16 GiB, 383 MiB/s |
| pressure: 4.3k prompt (total) | 106 s | 110 s | 65 s | 66 s |

1 / 2 / 4 calls: the second of two repetitions (the first warms the server up: ~10 tok/s lower at 1 call, ~20 at 2 calls,
about equal at 4).

- **Under pressure, no gain**, shown by the lock11 pair, which ran wholly under the copy job of the next section (on
  27.0 / 21.5 vs off 29.3 / 21.8 tok/s, phase 44 vs 43 s, the drive read at the same rate). The lock0 pair cannot
  settle it: off ran in `readpath1`, partly before the copy, on in `readpath2`, wholly under it, so a gain could be
  hidden by the copy (on was 6.1 / 4.1 vs 5.4 / 4.0 tok/s). Between runs the same unpatched path gave lock11 33.3 /
  25.4 tok/s in `medium5` and 29.3 / 21.8 here, 12-14 % apart, most of it the copy writing to the same drive. So
  the 4 KiB faults are not what limits the server when the RAM is taken; the limit is elsewhere (not found yet:
  candidates are the kernel reclaiming the page cache as fast as it is read, with the server unit at its 26 GiB cap
  in every config, and fault contention on the one mapping).
- **With the RAM free, 6-14 % slower** on every count (lock0 10-14 %, lock11 6-10 %; 1 call 50.3-50.8 vs 55.9-58.2 tok/s): most likely the
  `madvise` per layer and token, which costs time even when every page is already in RAM (the cause was not measured).
- The edit answer kept its fingerprint (`148cd89c03ecd176`) in every config: the computation is unchanged.
- Patch D stays off: `qwen4-lite.sh` does not set `LLAMA_MOE_CACHE_WILLNEED`, and the live binary is the one before it.
- `readpath1`'s lock0-on config was ended by the kill switch as the pressure phase started (swap 126 -> 201 MiB, limit
  +64 MiB; 55 MiB of it while the hog took the RAM, before any decode was recorded), the same effect as `medium4`:
  idle pages of other programs moved to swap. `readpath2` repeated the three remaining configs with the kill switch
  unchanged; it never fired. `readpath1`'s restore of fast at its end failed (the server stopped while starting; its
  log shows llama-server's fit of the GPU memory giving up); `readpath2` started right after and restored fast at its
  end. The lock0 off / on pair comes from the two runs: off from `readpath1` (its pressure phase under the copy, see
  the next section), on from `readpath2` (all under the copy); their RAM-free numbers agree (on: 50.7 vs 50.8 tok/s).
- The start lines of these two runs show an empty field after the environment: the script looked for the server's own
  "read ahead" log line, which llama-server does not send to the journal at its log level. `run-qwen4-medium.sh` now
  logs the server unit's environment there instead.

## Where the time goes under RAM pressure (`DIAG=1 run-qwen4-medium.sh diag1`), 2026-12-09

Owner: "Diagnose the real limit". `diag-sample.sh` recorded once a second, during the RAM-free "edit + code after it"
and the "pressure code + edit" phases, the kernel's reclaim and refaults, the server unit's cgroup, memory / io stall
time (PSI), the drive's reads, queue and busy time, and the server threads' states with the kernel stacks of the
waiting ones; `perf` sampled the server's CPU for 30 s of the pressure phase. `diag_summary.py` turns the samples into
rates (`runs/pc02/diag1-*.diag`, `diag1-*-press.perf.txt`). Normal binary (`build-fp`), models on the Sabrent.

**Caveat, found during this run:** from 02:05 a separate job (`pc02-aimove`, started with `sudo` from the owner's
account, not by this work) copied `<pc>/Data/AI` to `<pc>/Sabrent/AI` (545 GB by 03:20, unit capped at 4G,
nice 10, best-effort I/O at its lowest priority 7). It wrote to the drive measured here during this run, during all of `readpath2` and
during the pressure phase of `readpath1`'s lock0-off config (01:59-02:10). Of the Patch D pairs, lock11 ran wholly
under the copy (a fair pair); the lock0 pair is split (off in `readpath1`, partly before the copy; on in `readpath2`,
under it), so it cannot show a gain or its absence. Their absolute speeds and these rates are not clean; repeat once the copy is done.

| under pressure | lock0 | lock11 |
|---|---|---|
| drive read / of it refaults (pages read back soon after reclaim) | 814 / 817 MiB/s | 449 / 409 MiB/s |
| per read | 62 KiB | 57 KiB |
| requests in flight / drive busy | 8.3 / 69 % | 2.8 / 53 % |
| server threads: running / waiting on a page (D) | 3.0 / 2.8 | 4.2 / 1.5 |
| waiting threads' kernel stack: `folio_wait_bit_common<filemap_fault` (rest: no stack read) | 49 % | 29 % |
| server CPU (perf): libgomp barrier spin / expert dot products / kernel spinlock | 72 % / 4 % / 6 % | 66 % / 17 % / 3 % |
| memory stall (PSI full) / io stall (PSI full) | 6.5 % / 29 % | 7.6 % / 24 % |
| kswapd reclaim (scanned) / direct reclaim | 1298 / 66 MiB/s | 854 / 58 MiB/s |
| server unit memory | 6.3 GiB | 17.2 GiB (11 GiB of it locked) |

(RAM free, lock0: drive 2 MiB/s, no waiting threads, kswapd scanning 245 MiB/s while the page cache is full.)
During lock11's pressure phase a `top` sample (not saved) showed `kswapd0` and `kcompactd0` busy.

- **The experts thrash**: with 4 GiB left the server keeps 6 GiB (lock0) of the 20 GiB of experts; nearly every byte
  read is a refault. The lock is what keeps it lower (lock11 reads 55 % as much: 449 vs 814 MiB/s).
- **Not the request size**: the reads already arrive at ~60 KiB each (the patch's comment assumed one 4 KiB read per
  fault because the experts are mapped `MADV_RANDOM`; whether readahead or the block layer merging neighbouring
  faults makes them larger was not measured), and the drive is busy only
  53-69 % with 3-8 requests in flight; it can do 2.9 GiB/s with 2 MiB reads.
- **Not reclaim**: memory stall is 6.5-7.6 %, direct reclaim small (58-66 MiB/s against kswapd's 854-1298 MiB/s scanned).
- **Most likely the synchronous faults on the CPU's share of the misses** (an inference from the stacks and the
  profile, not a measured timeline; see the caveats under the clean rerun below): the 12 OpenMP threads split each expert's rows;
  a thread that touches a missing page blocks in `filemap_fault`, the others spin at the barrier (66-72 % of the
  server's CPU), so only the few blocked threads have reads in flight and each layer waits for a chain of them.
- Why Patch D did nothing: `MADV_WILLNEED` starts readahead, and the kernel's readahead allocates its pages without
  retrying (`__GFP_NORETRY`); with no free memory those allocations fail and the readahead stops (kernel behaviour, not
  measured here).
- Next (proposed, not done): read the missed experts that are not in RAM with direct I/O, many 2 MiB reads in flight,
  instead of faulting them in. The fork's MoE cache already has such a reader for GPU uploads
  (`LLAMA_MOE_CACHE_DIRECT_IO`), but it reads every miss from the SSD, even the ones in RAM (the lock11 collapse above).

## Models moved into the models folder; UD-IQ4_XS downloaded, 2026-12-09

Owner: "download but you can see the AI folder in sabrent, we shoud move the qwen4 and any models in staging to AI
folder, so staging is mostly codes or adapters or tests or tmp models", then (on the older copy) "no trash". After the
separate copy of `Data/AI` to `Sabrent/AI` passed its verify (5327 files, 584.5 GB, no difference, no extra), the GGUF
folders moved from `<pc>/Sabrent/AI Staging` into `<pc>/Sabrent/AI/LLM` (renames on the drive; registry rows
added to `AI/LLM/README.md`): `Qwen4-35B-A3B/UD-Q4_K_XL-mtp1207` -> `Qwen4-35B-A3B-GGUF/UD-Q4_K_XL`, `UD-IQ4_XS` (new)
and `Q4_K_M` beside it, `Inkling-2-Mini/{Q4_K_M,UD-Q4_K_XL}` -> `Inkling-2-Mini-GGUF/`. `qwen4-fast.sh` and
`qwen4-lite.sh` serve from `AI/LLM/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL` (deployed; `fast` restarted on it in 49 s; rollback
`/opt/llama/*.before-models.sh`). The earlier run scripts keep the paths they ran with (EVO, then `AI Staging`).
- The served UD-Q4_K_XL is Unsloth's current release: sha256 `df7f699d…` (shard 1) and `419b9385…` (engram) equal the
  Hugging Face LFS hashes. The older UD-Q4_K_XL copy (Dec 7 upload, before the MTP update; it differed near its end)
  was deleted permanently (owner's call): `<pc>/Sabrent/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/`, its shard 1 (sha256 `c70ce391…`,
  ~24.7 GB) and its name for the shared engram (the engram's data stays under the other quants' names). The UD-Q3_K_XL in `AI Staging` is also the older upload (`3ecae346…` vs
  `8f74f0d5…` now on Hugging Face), so the Q3 results above were measured on that version.
- UD-IQ4_XS (Unsloth Dynamic v3.1): 20,516,282,464 bytes downloaded with aria2 (16 connections, 12-14 MiB/s), sha256
  `9ac1d6d2…` equal to Hugging Face's; its engram is Hugging Face's same file (`419b9385…`), hard-linked, not downloaded.
- `tests/test_llama_modes.py` names a model by its path below `AI/LLM/` (a staging model through its move); it checks that
  every mode serves from there and failed when lite was left in staging and when fast was pointed at the Q3 file.

## Clean rerun: lite, lite with direct I/O, UD-IQ4_XS as lite (`chain-1209.sh`), 2026-12-09

Owner: "yes, after the copy" (repeat the diagnosis once the separate copy is done, and test the fork's direct-I/O
reader), then "download" (UD-IQ4_XS, test it as lite). Three runs one after another on a quiet PC-02, same pressure
test as above, `DIAG=1` (rates from `diag_summary.py`, CPU from `perf`), models on the Sabrent
(`runs/pc02/chain-1209.sh`, `base1*`, `dio1*`, `iq4a*`):
- `base1`: `qwen4-lite.sh` as deployed (UD-Q4_K_XL).
- `dio1`: `~/fp-bench/qwen4-lite-e.sh` = lite with `--moe-cache-cpu-share 0` (every missed expert goes to the GPU)
  and `LLAMA_MOE_CACHE_DIRECT_IO=1` (the fork's reader: 2 MiB `O_DIRECT` reads straight from the file).
- `iq4a`: `~/fp-bench/qwen4-lite-iq4.sh` = lite serving UD-IQ4_XS; its 11 GiB lock plan
  (`runs/pc02/lock-pairs-iq4xs-11.json`, 6931 pairs) covers 96.9 % of the experts' decode uses (UD-Q4_K_XL's: 92.7 %).
  Both plans rank the experts by the same trace (`moe-trace.bin`, recorded on UD-Q4_K_XL): the same model routes
  through the same router, but the quantization can move some choices, so IQ4's coverage is counted on Q4's routing
  (not re-traced on UD-IQ4_XS). The measured speeds below are with this plan.

| | lite lock0 | lite lock11 | dio lock0 | dio lock11 | IQ4 lock0 | IQ4 **lock11** |
|---|---|---|---|---|---|---|
| RAM free: 1 / 2 / 4 calls, tok/s | 58.0 / 66.1 / 63.5 | 58.0 / 66.2 / 60.9 | 10.4 / 13.4 / 9.1 | 10.4 / 13.1 / 9.5 | 62.5 / 74.8 / 77.7 | **62.6 / 75.0 / 78.8** |
| busy 60k prompt | 135 s | 136 s | 454 s | 462 s | 114 s | **114 s** |
| pressure: code / edit, tok/s | 4.0 / 4.2 | 32.0 / 24.2 | 10.2 / 20.5 | 10.9 / 20.9 | 7.7 / 6.5 | **48.1 / 63.6** |
| pressure: code + edit phase, read | 254 s, 209 GiB | 39 s, 14.4 GiB | 77 s, 182 GiB | 73 s, 179 GiB | 147 s, 152 GiB | **20 s, 4.2 GiB** |
| pressure: 4.3k prompt (total) | 100 s | 59 s | 31 s | 31 s | 67 s | **24 s** |
| pressure: drive read / KiB per read / in flight | 846 MiB/s / 65 / 5.0 | 387 / 55 / 2.4 | 2437 / 117 / 33 | 2522 / 117 / 34 | 1056 / 58 / 4.6 | 225 / 35 / 1.4 |
| pressure: refaults / kswapd scan | 849 / 1060 MiB/s | 391 / 647 | 0.6 / 1.6 | 0.1 / 0.4 | 1060 / 1315 | 228 / 324 |
| pressure: CPU in the OpenMP barrier spin | 72 % | 60 % | 47 % | 49 % | 67 % | 57 % |

1 / 2 / 4 calls: the second of two repetitions (the first warms the server up: ~10 tok/s lower at 1 call, ~20 at 2 calls,
about equal at 4).

- **The clean baseline matches `medium5`** (lock11 32.0 / 24.2 vs 33.3 / 25.4 tok/s, 4.3k prompt 59 vs 56 s), so
  `diag1`'s lower speeds (25.7 / 19.6) were the copy job. The diagnosis holds on the quiet drive: lock0 refaults
  nearly every byte it reads (849 of 846 MiB/s), reads ~60 KiB at a time with 5 in flight, the drive 71 % busy, and
  72 % of the server's CPU spins at the OpenMP barrier while 2.5 threads wait in `filemap_fault`.
- **Direct I/O reads the drive at its limit, but reads everything.** With the fork's reader the misses are read in
  117 KiB requests with 33-34 in flight at 2.4-2.5 GiB/s (the drive's 2 MiB random-read ceiling is 2.9 GiB/s),
  without touching the page cache: no reclaim, no refaults, no memory stall. Under pressure without a lock this is
  2.5x (code) and 5x (edit) faster than the page cache, and the 4.3k prompt takes 31 s instead of 100 s. But the reader
  does not know what is already in RAM: it reads every miss from the SSD, so with the RAM free it is 5.6x slower
  (10.4 vs 58 tok/s, 60k prompt 454 vs 135 s, 1.23 TB = 1.12 TiB read), and the 11 GiB lock gives it nothing (lock11 = lock0).
  Not usable as it is.
- **UD-IQ4_XS is faster everywhere on PC-02.** With the RAM free: 1 call 62.6 vs 58.0 tok/s (+8 %), 4 calls 78.8 vs
  60.9-63.5 (+24-29 %), 60k prompt 114 vs 135 s (-16 %). Under pressure with the 11 GiB lock: code 48.1 vs 32.0
  (+50 %), edit 63.6 vs 24.2 (2.6x), 4.3k prompt 24 vs 59 s; the phase read 4.2 GiB instead of 14.4 GiB. The file is
  3.9 GiB smaller (its experts 3.7 GiB: 18,001,952,768 vs 21,944,598,528 bytes; server unit 24.0 vs 25.5 GiB) and the
  same lock holds a larger share of its experts. Without the lock
  it also thrashes (7.7 / 6.5 tok/s).
- Its quality cost is not measured here. Unsloth's own table for this model: KLD 0.0532 vs 0.0375 (UD-Q4_K_XL),
  top-1 agreement 91.8 vs 93.2 %, their accuracy and BFCL scores equal or higher (95.2 vs 95.0 %, 0.868 vs 0.863).
  The edit answer kept its fingerprint (`148cd89c03ecd176`) in every config of all three runs, UD-IQ4_XS included; the
  code answers differ in each run (sampled text, MTP acceptance 0.58-0.81), so code tok/s carries that spread.
- The bench scripts of the three runs are saved as `runs/pc02/qwen4-lite-{d,e,iq4}.sh` (copies of `qwen4-lite.sh` with
  the binary, `--moe-cache-cpu-share 0`, or the model file changed), as they were at this run: `qwen4-lite-d.sh` was
  made for `readpath1/2` from the lite script of that day (model in `AI Staging`) and later followed the model move, so
  its model path and its lock comment are not the ones `readpath1/2` ran with; its other flags are. `dio1` changes two things at once (all misses to
  the GPU, and direct I/O).
- How the rates were taken: `perf` samples a fixed 30 s from the start of the pressure phase; IQ4 lock11's phase lasted
  20 s, so its CPU share includes ~10 s of an idle server. "Barrier spin" is the share of two addresses in libgomp
  (`0x26a80`, `0x26c70`, no symbols in the library), read as the OpenMP barrier's spin-wait loop: an inference, not a
  resolved symbol. The kernel stacks of waiting threads could not be read for part of the samples (the blank stack in
  `diag_summary.py`'s list), so the `filemap_fault` shares are lower bounds.
- Next (proposed, not done): (1) a quality check of UD-IQ4_XS against UD-Q4_K_XL on our own evals before it serves;
  (2) Patch E: send a miss through direct I/O only when its pages are not in RAM (`mincore` on the expert's range),
  keep resident misses on the CPU path. Expected: RAM-free speeds unchanged, lock0 under pressure near the dio numbers,
  lock11 above both.

## Full eval of UD-IQ4_XS (`run-qwen4-iq4-eval.sh`), 2026-12-09 — agent / coding

Owner: "Do the full Eval test for the new XS". Every server was mode fast's exact flag set (`/opt/llama/qwen4-fast.sh`)
with only the model file and port changed, a fresh server per part, swap watched (199 MiB at the start, 201 at the
end). The same evals, seeds and settings as UD-Q4_K_XL's earlier runs, so each problem pairs with its Q4 verdict:
the A/B/C/D eval (greedy; Q4 = setup D, fast's flags at 2 slots: `-np 2` instead of 3), the 3 sampled rounds (Q4 =
`abc-r*-B`, `run-qwen4-mtp1207-abc.sh`: the same file, binary and drafting depth, but `-np 2`, `-c 131072` per server
instead of fast's one 96k pool `-kvu -c 98304`, experts through mmap instead of pinned, MoE cache 1500 instead of 2024,
`--cache-ram 2048` instead of 1024 and no `-ctxcp 8`, draft KV q8_0 instead of q4_0, no draft ubatch 256), and the KL
/ perplexity run of the Q3 test (no server). The serving setup can change which tokens are sampled (other batch
sizes, other numerics), not the model; the KL run compares the two files alone. Generated code ran in the
locked-down unit. Data `runs/pc02/iqe/`, log `runs/pc02/iqe.result`. Took 44 min.

| | UD-Q4_K_XL | UD-IQ4_XS | only Q4 / only IQ4 |
|---|---|---|---|
| HumanEval 41, greedy | 37 | 39 | 0 / 2 (108, 140) |
| GSM8K 51, greedy | 47 | 49 | 0 / 2 (182, 754) |
| OpenCode deletion edit / simple delete | 6 / 6, 2 / 2 | 6 / 6, 2 / 2 | |
| HumanEval 82, sampled, seed 1 | 77 | 78 | 0 / 1 |
| LiveCodeBench a (50), seed 2 | 9 | 4 | 5 / 0 |
| LiveCodeBench b (50), seed 3 | 6 | 6 | 3 / 3 |
| **3 sampled rounds (182)** | **92** | **88** | **8 / 4 (sign test p = 0.39)** |
| KL vs Q4's logits, 8k scored tokens of code (16k context): KLD / 99 % KLD / same top token / PPL ratio | — | 0.045 / 0.73 / 94.7 % / 1.004 ± 0.004 (q8_0 KV: 0.043 / 0.68 / 94.8 % / 1.008) | |
| decode chat / code / edit, tok/s (fast) | 55.2 / 59.6 / 122.8 | **63.6 / 61.9 / 141.6** | |
| HumanEval / GSM8K answer tok/s (fast) | 87.2 / 62.2 | **103.4 / 71.6** | |
| seconds per HumanEval answer (fast) | 3.04 | **2.54** | |
| prompt new4k / agent / agent-replay, s (fast) | 6.08 / 3.06 / 7.50 | **5.29 / 2.56 / 6.56** | |
| RAM available in the eval run, at the start / after the eval set | 5670 / 3736 MiB | 9944 / 7976 MiB | |

- **Coding, maths and tool calls tie or favour UD-IQ4_XS** on the greedy set and HumanEval: 5 problems only IQ4 passed,
  none only Q4. The tool-call edits are all correct.
- **Hard 2025 contest problems lean to UD-Q4_K_XL**: LiveCodeBench 15 vs 10 of 100 (8 only Q4, 3 only IQ4; sign test
  p = 0.23 for LiveCodeBench alone), not significant at one sample per problem. The same direction as Q3 (7 vs 13
  of 100, p = 0.11) and within the spread of Q4's own runs on these problems (old head 13, new head 15).
- **Distance from Q4** (not from the full-precision model): KLD 0.045, same top token 94.7 %; Q3 measured 0.037 /
  94.9 % on the same text. Perplexity is equal within the error (ratio 1.004 ± 0.004). Unsloth's table, against BF16:
  UD-Q4_K_XL 0.0375, UD-IQ4_XS 0.0532, UD-Q3_K_XL 0.0569.
- **Faster on fast**: decode +4-15 %, answers +15-19 %, prompts -13-16 %, and ~4.2 GiB more RAM available in the
  same eval (9944 vs 5670 MiB at the start, 7976 vs 3736 MiB after the eval set; pinned experts are 3.7 GiB smaller). The Q4 column is the A/B/C/D run of 2026-12-08 (setup D at 2 slots, 1.1 GB of swap in use then,
  0.2 GB now); the clean lite rerun above (`base1` vs `iq4a`, same day, same setup) shows the same direction. The rounds' speeds are not compared: Q4's ran on another setup.
- At this point both modes still served UD-Q4_K_XL; they were switched in v0.4.36 (next section).

## Both modes on UD-IQ4_XS; UD-Q4_K_XL kept as the backup (v0.4.36), 2026-12-09

Owner: "Switch to XS, but keep XL in ai folder as backup", then "Remove the outdated XL" (deleted permanently, not
to the Trash, the owner's call).
- `qwen4-fast.sh` and `qwen4-lite.sh` serve `AI/LLM/Qwen4-35B-A3B-GGUF/UD-IQ4_XS` with unchanged flags (the setup the
  full eval ran). `lite`'s lock list `/opt/llama/qwen4-lite-lock.json` is now the UD-IQ4_XS plan
  (`runs/pc02/lock-pairs-iq4xs-11.json`: 6931 pairs, 97 % of the decode uses as routed by UD-Q4_K_XL in the trace
  the plan was made from; not re-traced on UD-IQ4_XS). Deployed; rollbacks
  `/opt/llama/qwen4-{fast,lite}.before-iq4.sh`, `qwen4-lite-lock.before-iq4.json`, `expert_lock.before-iq4.py`.
- UD-Q4_K_XL stays in `AI/LLM/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL`, marked in the registry (`AI/LLM/README.md`) as the backup;
  UD-IQ4_XS is marked as served. Registry before the change: `~/fp-bench/LLM-README.before-iq4.md` on PC-02.
- The outdated UD-Q3_K_XL (`AI Staging/Qwen4-35B-A3B/UD-Q3_K_XL`, the Dec 7 upload) was deleted permanently, and its
  two folders, empty after that, went with it: its own shard (19.4 GB) and its name for the shared engram, which keeps 2 links (UD-IQ4_XS and
  UD-Q4_K_XL). The Sabrent went from 252 to 270 GB free. `AI Staging` holds `eval-data` and `fp-bench-test-models`.
- `expert_lock.py` now refuses a lock plan made for another model file: a plan records the expert bytes of the file it
  was planned on (UD-Q4_K_XL 21,944,598,528, UD-IQ4_XS 18,001,952,768), and its pairs would still lock on another quant,
  just not that file's most used experts. Checked live: the old plan against the UD-IQ4_XS file stops with
  "lock plan made for another model file". `tests/test_llama_expert_lock.py` checks it and failed before (no check)
  and on a weakened check (refusing only a plan without the size).
- `tests/test_llama_modes.py` now takes the model both modes must serve from the full eval (`run-qwen4-iq4-eval.sh`),
  with setup D's flags as before; it failed while the modes still served UD-Q4_K_XL.
- Live check (`runs/pc02/iq4-live-check.txt`): lite up in 35 s, 11.0 GiB locked (6931 pairs, 10.6 s), RAM available
  16463 MiB, a 200-token answer at 67.2 tok/s; fast up in 27 s, RAM available 9940 MiB right after
  the start and 9375 MiB after two answers (UD-Q4_K_XL right after the same start: 6049-6157 MiB, the restore lines of
  `readpath2`, `base1` and `iqe`), VRAM
  7241 MiB,
  answers at 67.6 and 77.6 tok/s. qwen4-server is on fast.

## llama.cpp moved from /opt/llama to the EVO (v0.4.42), 2026-12-09

Owner's PC-02 drive rule : system drives stay clean; the EVO holds
the apps that run on PC-02's Linux, the Sabrent the AI models. The read-aloud app's maintainer moved `/opt/llama` to
`<pc>/EVO/llama.cpp/` (`source/` = the checkout, branch fp-checkpoints with its builds; `server/` = the mode
scripts, `qwen4-mode`, `expert_lock.py`, the lock list; `jobs/`; `old/` = the `*.before-*` copies and old binaries)
and put `/opt/llama` in the owner's Trash; the converter venv is `<pc>/EVO/venv/llama-convert`. qwen4-server was
stopped before the move (the owner freed its RAM and VRAM for the read-aloud app) and stays stopped.
- The scripts in use name the new place: `qwen4-fast.sh`, `qwen4-lite.sh`, `qwen4-mode`, `expert_lock.py`,
  `gguf_diff.py`, `run-qwen4-medium.sh`, `run-qwen4-iq4-eval.sh`, `check-qwen4-live.sh` (`/opt/llama/llama.cpp` ->
  `.../llama.cpp/source`, other `/opt/llama/<file>` -> `.../llama.cpp/server/<file>`). Scripts of finished runs keep
  the paths they ran with (most also name model folders that have since moved).
- The four deployed files in `server/` equal the repo's byte for byte; the bench copies in `~/fp-bench` were rewritten
  the same way (41 files; the previous ones in `~/fp-bench/before-evo/`) and pass `bash -n` / `py_compile`. Every EVO
  path the in-use scripts name exists. Read-only checks: `qwen4-mode status` reports "not running"; `expert_lock.py`
  from its new place reads the model through `source/gguf-py` and refuses the UD-Q4_K_XL plan on the UD-IQ4_XS file.
  The server was not started.
- `tests/test_llama_install_paths.py` checks that the scripts in use name `<pc>/EVO/llama.cpp/` (its `source` or
  `server` folder) and never `/opt/llama`; both checks failed before the rewrite. `tests/test_llama_modes.py` compares a
  mode's binary by its path below the llama.cpp checkout, so the measured setups (run at `/opt/llama`) still match.

## The bench folder moved from ~/fp-bench to AI Staging (v0.4.43), 2026-12-09

Owner: "so it should be in AI staging", then "move, edit the paths, and rm the original after the move". The bench
folder (run scripts, clients, eval data, raw runs; 120 MB, 531 files) was on PC-02's system drive. It now lives in
`<pc>/Sabrent/AI Staging/fp-bench` (the owner's staging folder for code, adapters, tests and temporary models).
- Copied with `cp -a`, then checked: the same 531 sha256 sums and the same tree. Before the original was deleted it was
  checked again (unchanged since the copy; the copy differed only in the three scripts below) and nothing used it. The
  original was then deleted permanently (owner's call, not to the Trash). The system drive no longer holds it.
- The scripts in use (`run-qwen4-medium.sh`, `run-qwen4-iq4-eval.sh`, `check-qwen4-live.sh`) set
  `B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}` and `cd "$B"`; every absolute use is quoted (the path has a
  space). systemd splits `ReadWritePaths=` at spaces ("Invalid ReadWritePaths" in a test unit), so the check unit gets
  `-p "ReadWritePaths=\"$B/runs\""`; `WorkingDirectory=` and `StandardOutput=append:` take the path as it is (tested
  with throwaway units; the sandbox still kept writes outside `runs/` out). The eval data is named relative to `$B`.
  `run-qwen4-medium.sh` now passes each config field to `run` as one argument (a lock list below `$B` has a space).
- Checked on PC-02 without a server: the three scripts pass `bash -n`; the pressure run's lines give the bench's
  `qwen4-lite.sh`, its UD-IQ4_XS model on `nvme0n1` and the lock list on the EVO, all readable; the check unit built
  as the eval builds it re-scored the 41 saved HumanEval answers of `iqe` at 39 / 41, as recorded.
- Scripts of finished runs keep `~/fp-bench` (they ran there; their bench copies are in the new folder unchanged).
- Tests: `test_llama_install_paths.py` checks that the scripts in use run in the bench folder in AI Staging and name
  no `~/fp-bench`; `test_llama_modes.py` runs the pressure run's lines with the bench at a path with a space and checks
  that config fields with spaces reach `run` whole. All four failed on the scripts before the change.
  Branch audit round 1: a further rule in `test_llama_install_paths.py` reads each script in use as a whole and fails
  on any `$B` outside double quotes (comments skipped) and on a `ReadWritePaths=` with `$B` without inner quotes; it
  caught each of eight mutants (one quote removed: the check unit's `ReadWritePaths`, `WorkingDirectory`, the log
  path, the perplexity text, the sampler, the hog's file, the locker's ready file, the live check's `cd`).
  Round 2: the rule also watches every variable a script sets from `$B` (`LITE` in the pressure run, whose server
  unit starts `"$LITE"`); an unquoted `$LITE` there now fails it.

# Context sleep (Patch E): the GPU handed over in seconds, 2026-12-09 — the read-aloud app's GPU switching

Owner: "Yes, plan step 1", then "Go, with both extras". Why: the read-aloud app's plan 6 hands PC-02's GPU first come, first
served between qwen4 (our `server/qwen4-lite.sh` by default, `qwen4-fast.sh` as an option) and Breeze (read-aloud,
4.3 GB). Upstream's `--sleep-idle-seconds` frees the whole model; a wake loads it again (lite 11 s after the first
start, fast 26–27 s, the read-aloud app's phase 1/1b) and aborts the server if the GPU is taken.

Patch E (`patches/0006-fp-context-sleep.patch`, fork branch `fp-ctxsleep`, built in `source/build-sleep`; the live
`build-fp` is unchanged):
- `--sleep-mode context` (default `full`, upstream's behaviour): a sleep frees the target and draft (MTP) contexts:
  KV cache, recurrent state, MoE cache, compute buffers, CUDA graphs. The model stays: pinned or mapped experts in
  RAM, dense weights on the GPU. A wake creates the contexts again with the parameters of the first ones
  (`common_init_result::free_context()` / `create_context()`), warms up and re-attaches the slots.
- Each slot's prompt (tokens, context checkpoints, lora) and its sequence state in both contexts are kept in RAM over
  the sleep and restored on wake; the RAM prompt cache is kept too.
- A wake first checks that the GPU has what the contexts freed plus 256 MiB (a context created without room can abort
  in the backend mid-batch instead of failing). If not, it retries every 0.5 s for `--sleep-wake-timeout` s
  (default 10); then the waiting requests get 503 and the server stays asleep, ready for the next try. Upstream's
  `GGML_ABORT("failed to reload model after sleeping")` stays for `full` only.
- `POST /sleep`: sleep now instead of after the idle time (409 at once while a request keeps the server awake; 503
  if it did not sleep within 10 s; 501 without `--sleep-idle-seconds`).
- Touches `common/` (`common_init_result`, the threadpool attach, two flags) and `tools/server/` (the sleep state,
  the queue's wake retry and give-up, the route, the 503 error type, README); no engine code.

Tests (fork `tools/server/tests/unit/test_sleep_context.py`, Qwen3.5-0.8B UD-Q4_K_XL with its MTP layer, 2 slots,
~1k-token prompts, `--cache-ram 0` except where the RAM cache is the subject): 11 pass (`runs/pc02/ctxsleep-08b-tests.txt`).
They check, through the server's behaviour and its log: asleep, the process holds at most its model buffer + 400 MiB
(CUDA context) and less than awake; a wake loads no tensors; `full` still frees the model and loads it again; both
slots' conversations come back with the same reuse (`cache_n`), the same greedy text and the same drafts (`draft_n`,
accepted) as awake; a conversation evicted to the RAM prompt cache comes back from it after a wake as it did awake;
the idle timer still sleeps and a request wakes; with another program holding all but 64 MiB, a request gets 503,
`/health` answers, the server stays asleep, and after the program exits the next request gets the kept conversation;
with room for the contexts but not the 256 MiB margin, 503 too; when the program exits 2 s into an 8 s wake timeout,
the waiting request is answered; `/sleep` sleeps at once, refuses in under 2 s with 409 while a request runs, and
answers 501 without `--sleep-idle-seconds`. Upstream's `unit/test_sleep.py` (full mode) run on the same model
(`upstream_sleep_on_local_model.py`): 4 / 4 on the patched and on the live binary. All on the final fork commit
`20a63ed`, 2026-12-09 18:44 (the file's header names the commit and the binary's build time).
On the 0.8B (same file): the contexts freed 280 MiB; a 1k-token prompt kept in RAM 45 MiB per slot (draft 3.3 MiB);
a wake took 59.5–162 ms; the no-room wake was refused at 63 MiB and at 407 MiB free (280 + 128, under the margin).
- Mutation check (`mutate-sleep.sh`, `runs/pc02/ctxsleep-mutate.result`): 12 deliberate breaks, each built and run
  against the tests, all 12 caught: the flag ignored, contexts not freed, the model reloaded on wake, kept prompts not
  restored, draft state not restored, no room check, a failed wake aborting, a request ignoring a failed wake,
  `/sleep` waiting out a request, a wake without retries, the RAM prompt cache dropped on wake, `/sleep` not
  sleeping; run on the final fork commit `20a63ed`, whose tree the run restored and which then passed 11 / 11. The
  script checks the fork tree is clean first, restores the committed files and rebuilds the binary on any exit, and
  bounds each test run (30 min). Branch audit round 4 added two mutants, run alone (`ONLY=`, same file): a smaller
  wake margin, and a refused request left in flight; both caught (14 of 14). The full-mode test's guard (it fails if
  `nvidia-smi` does not list the server) was seen failing with an `nvidia-smi` that lists nothing
  (`runs/pc02/ctxsleep-guard-check.txt`).
  Earlier rounds: the first left three uncaught, each a gap in the tests (the draft state was 0.1 MiB with 15-token
  prompts; the no-room case only tested a GPU too full for any context; one mutant broke an upstream guard behind the
  endpoint's own check); branch audit round 1 found two more paths no test covered (a wake that retries and
  succeeds, the RAM prompt cache over a sleep). A run before all that was void: a test server left on port 8095 by
  a skipped conftest fixture answered for every mutant; the tests and the script now refuse to run when the port is
  taken. The script now restores the fork's committed files on any exit and refuses a tree with changes.
- Limits: the room check sums the free memory of all GPUs, and it takes what the contexts need from the free memory
  just before and after the sleep; another program allocating or freeing at that moment skews it (a measured 0 skips
  the check). A program that takes the memory between the check and the context creation can still make the backend
  abort. A request that arrives just before a wake attempt gives up gets its 503 then, not a full timeout later. The
  kept slot states take RAM, bounded by the KV pool's size (565 MiB for a 36k slot on Qwen4). A multimodal projector
  stays loaded over the sleep. The wake's 503 message names a full GPU, the only cause seen. While a wake retries,
  `POST /sleep` answers that the server sleeps (it does, until the wake succeeds). Untested: `/sleep`'s 503 when the
  server does not go to sleep within 10 s (no way found to hold the loop that long without a request, which gives
  409), and a slot whose state cannot be read at the sleep (its prompt is cleared; the wake rebuilds every slot).
- Branch audit round 3 found a race: a `POST /sleep` that takes the lock right after a wake, before the request that
  woke the server is in flight, could put the server back to sleep and strand that request until its client gave
  up. Fixed twice over (fork `20a63ed`): a waiting request asks for a wake again whenever it finds the server asleep,
  and the loop does not sleep while a woken request is not yet in flight. Untested: four threads sending `/sleep`
  while a held wake completed passed 3 / 3 also on a build without the second guard (the window is not hit from
  outside), so that test was dropped rather than kept as one that cannot fail. The queue's other notifications now
  wake every waiter (`request_sleep()` and waking requests share the condition with the loop).

Qwen4 UD-IQ4_XS (`run-qwen4-sleep.sh`, `sleep_probe.py`; each mode's script exactly as the read-aloud app runs it with only the
binary swapped for `build-sleep` and `--sleep-mode context --sleep-idle-seconds 3600 -lv 4` appended; one
36,000-token conversation from the corpus, 128-token greedy answers; `runs/pc02/ctxsleep-{lite,fast}.jsonl`,
`ctxsleep-qwen4-server.txt`, `ctxsleep-qwen4.result`, `ctxsleep-summary.json`), on the final fork commit `20a63ed`,
2026-12-09 18:30 (a first run at 16:41 on the first Patch E commit, before the branch audits' queue changes, gave
the same figures within 0.1 s and 1 tok/s; its records are in the git history of these files):

| | lite | fast |
|---|---|---|
| `POST /sleep` | 0.45 s | 0.46 s |
| server's GPU memory awake → asleep | 7,422 → 2,268 MiB | 7,310 → 2,268 MiB |
| the contexts freed (server log) | 5,078–5,154 MiB | 4,966–5,042 MiB |
| a 4.3 GB allocation by another program while asleep (Breeze's size) | fits, 1,126 MiB left | fits, 1,092 MiB left |
| server-side wake (contexts created, warm-up, slot restored) | 696–700 ms | 574–622 ms |
| same prompt + answer: awake → right after a wake | 2.32 → 3.56 s (+1.24 s) | 2.21 → 3.14 s (+0.93 s) |
| prompt reused after the wake (awake: 35,996) | 35,996 | 35,996 |
| that prompt read cold, for comparison | 59.7 s | 41.9 s |
| decode: awake / first answer after a wake / warm again | 58.3 / 53.4 / 58.0 tok/s | 61.0 / 57.6 / 61.1 tok/s |
| a wake with all but 64 MiB of the GPU taken | 503 after 10.0 s, server up; next request 200 | the same |
| slot state kept in RAM over the sleep | 565 MiB (draft 26.5) | 565 MiB |

- What stays on the GPU asleep: the dense weights (`CUDA0 model buffer size = 2053.94 MiB`) and the CUDA context
  (~214 MiB). The read-aloud app's handover today (their phase 1b, a 35.9k prompt, their figures) costs a restart (lite 11 s,
  fast 26–27 s) plus reading the prompt again (45.0 / 32.8 s) or restoring a saved slot file (0.33 / 1.83 s); with
  context sleep it costs ~1 s and the slot stays. This run's cold read of its own 36k prompt (59.7 / 41.9 s) was
  the first request after the start and is a different prompt.
- The answer after a wake is not always the awake answer word for word: the MoE cache starts empty, so more expert
  work runs on the CPU for the first tokens, and the different rounding moves greedy text after ~140 characters
  (both modes). It equals the first, cold answer exactly, and the warm repeat equals the awake one: the sleep keeps
  the conversation's state (`cache_n` identical), the cache placement changes the rounding. `sleep_probe.py` counts
  a conversation as kept by its reuse and reports the answer comparison beside it (first version required both;
  changed after the first run, `tests/test_llama_sleep_probe.py`). The final run's summaries (current version): kept
  in both modes, `same_answer_as_awake: false`, `same_answer_as_cold_first: true`.
- `run-qwen4-sleep.sh` refuses to start a mode while something already answers `/health` on its port (8081); a
  listener that does not answer makes the unit fail to start, reported as "DID NOT START".
- Swap: 33 → 48 MiB at fast's start (the first run: 0 → 32; as the read-aloud app saw, idle daemons pushed out by the pinned
  experts), unchanged after.

# mlx-fastpath

Measured, audited runtime speedups for MLX / mlx-lm / mlx-optiq on Apple Silicon (M5, 24 GB).
Nothing inside mlx, mlx-lm or optiq is edited: everything is swapped in at runtime by `apply()`, and
`apply()` refuses (runs stock) on package versions it was not tested on.

| Qwen3.5-9B-OptiQ-4bit, greedy | Plain | With mlx-fastpath |
|---|---|---|
| Decode, short / 4k / 8k / 16k / 32k | 17.9 / 17.2 / 16.9 / 16.1 / 15.0 tok/s | 30.8 / 25.3 / 25.4 / 23.6 / 21.5 |
| Code edit / copy from prompt (n-gram + MTP) | 17.3 / 17.3 | 71 / 59 |
| Prefill 4k / 16k / 32k | 614 / 627 / 483 tok/s | 836 / 772 / 664 |

All audited: hidden-code task 3/3, plain-model re-score, loop check, independent timing, no swap.
Table measured on mlx 0.32.3 / mlx-lm 0.31.3 / mlx-optiq 0.8.1. On the current tested stack (mlx 0.32.4 /
mlx-lm 0.32.2 / mlx-optiq 0.8.5) the 4k decode check measured 29.2 tok/s (`research/batch5/results.md`).

**Status:** research code, published as is. It patches private internals of exactly the versions in
`mlx_fastpath/apply.py` (`TESTED`) and runs stock on anything else. Not maintained for later releases.

## Use

```python
import mlx_fastpath as fp
with fp.MemoryGuard(min_free_gb=11, max_footprint_gb=10):     # refuse / stop instead of swapping
    engine = fp.load("…/Qwen3.5-9B-OptiQ-4bit")                # load BEFORE importing optiq (7.2 vs 10.9 GB peak)
    fp.apply()
    stats = fp.generate(engine, prompt_ids, max_tokens=256)     # MTP depth 2; 4-bit KV above 24k tokens
    ids = fp.generate_ngram(engine, prompt_ids)                # when the answer copies from the prompt
    pc = fp.PromptCache(max_bytes=2 << 30)                     # reuse prompt prefixes across calls
    stats = fp.generate(engine, prompt_ids, cache=pc)          # repeat / follow-up: only tokens after the last checkpoint
```

Server: `mlx-fastpath serve --model … --mtp --mtp-depth 2 [--ngram-draft 8]` (optiq's own server, patched).
Versions: `mlx-fastpath versions`.

## What it does
- `attention`: GQA fold for verify (gqa·qL ≥ 16) and a fused 4-bit/8-bit KV attention kernel (qL ≤ 3), folded quantized matmuls (qL 4–16).
- `draft`: 32k-vocab MTP draft head (engine MTP and optiq's n-gram speculator), optiq's fused GDN capture.
- `prefill`: LM head on the last prompt position only, 1024-token chunks.
- `prompt_cache`: `PromptCache` for `generate` / `generate_ngram` (in-process; `mlx-fastpath serve` already has optiq's
  server cache). Checkpoints at the ends of the first and last chat turns and at prompt length − 1 (attention-only
  models: length − 1 only), each stored only if it adds ≥ `min_tokens` (64) to the previous one; the last one stored is
  a full entry and the prompt's remaining tokens go to the engine in one pass (a chat repeat re-prefills the generation
  prompt, plus anything under 64 tokens past the last checkpoint; a new prompt costs one pass more than its prefill
  blocks per checkpoint stored off the block grid: `len − 1`, a chat prompt's turn ends, a junction, or every
  snapshot when `snapshot_every` is not a multiple of `prefill_step`; a turn end under 64 tokens past a snapshot is
  not stored). Hybrid models (Qwen3.5: GDN layers can't be
  trimmed) store the earlier checkpoints as snapshots: a copy of the GDN state only (18.6 MB on the 2B), restored
  together with the prompt's own full entry cut back to that point (bit for bit that prompt's state there, copying only the KV rows up to it). Snapshots also every
  `snapshot_every` (2048) tokens and, when a new prompt leaves a stored one ≥ 512 tokens past what it reused, at that
  point, so the same document with a second question reuses it up to the last 2048 boundary and a third question up
  to where the second left the first. A snapshot is evicted before its prompt's entry and goes with it; prefill
  chunks stay on the `prefill_step` grid wherever a prompt resumes (a checkpoint off the grid splits a chunk, so the
  cached text can differ from the uncached text at bf16 near-ties). An attention-only model cuts a longer saved prompt
  back instead. Least recently used evicted first (MLX's buffer pool is kept unless it outgrows `max_bytes`); lookup
  walks the new prompt once (attention-only models then search the stored branches breadth first, each node once), so
  for hybrid models its cost does not grow with the stored prompts (mlx-lm 0.32.2's own search: 0.16 s next to a
  stored 16k prompt, 2.8 s next to a 64k one); up to `max_entries` (64) entries, snapshots included (`snapshot_every`, `min_tokens` and `max_entries` below 1
  are refused with `ValueError`); stored entries,
  waiting snapshots (the earliest dropped first) and the working copy ≤ `max_bytes` before a fetch copy, after every prefill chunk
  (`apply(prefill_step=)`, 1024 by default), at checkpoints and before the engine's last pass (decode growth not
  counted, nor the moment 4-bit KV is made; a working copy larger than `max_bytes` exceeds it); entries kept apart
  per model and always bf16 (with 4-bit KV the engine quantises the working copy after prefill, as without the cache).
  A cached run can split from the uncached greedy text at bf16 near-ties (different prefill pieces); measured on
  Qwen3.5-2B (M1, 16 GB): 16k repeat 37.6 s → 0.15 s, follow-up 37.7 s → 0.50 s; stores prompts up to ~31k tokens on the
  9B at the 2 GB default (`research/prompt_cache/results.md`). M5 shared-start benchmark vs no cache, mlx-lm and
  oMLX: `research/prompt_cache/v3/results.md` (measured at 0.1.13, rechecked at 0.1.16 and 0.1.23 with the
  same reuse and text; 0.1.13: same document + new question 16x at 4k, 54x at 16k vs no
  cache, 2.8x / 2.5x faster than oMLX; a prompt with nothing shared +0.2 %, inside the noise; v2 numbers in
  `research/prompt_cache/v2`). Gemma 4 past its sliding window is not covered (a new conversation
  there reuses nothing; the snapshot path for window layers is untested there).
- `guard`: `MemoryGuard`. `load`: safe load order.
- `assistant`: optiq's Gemma 4 `-assistant` drafting loop with a settable draft length. `apply(assistant_gamma=1)`
  replaces `optiq serve --drafter`'s fixed 2: on E2B int4 (M1) gamma 1 was faster in all 26 runs measured, +6.7% mean.
  `"auto"` (per-pass choice) is opt-in: it averaged level with gamma 2, below the best fixed gamma
  (`research/gemma/results.md`). Default: optiq's loop untouched.
- In mlx-lm's own loop (no optiq engine), only `attention` acts: `attention.enable()`, then mlx-lm with
  `kv_bits=4` decodes 1.07-1.49x faster at 16k-32k on Qwen3.5 0.8B/2B (M1); tokens split at close calls, no measurable accuracy difference
  (`research/mlxlm/results.md`).

## Develop / release
- Prototypes and evidence: `research/` (Kmic-68 study in `research/kmic68/`). Not installed.
- `research/loop/`: looping a block of a normal Qwen3.5's layers (no training: 0.4-1.9% of the gap to the next size; a small learned gate
  trained on the research notes improved unseen WikiText where a same-size plain adapter did not). Research only.
- Install into the env that already has mlx, mlx-lm and mlx-optiq: `pip install --no-deps --no-build-isolation .`
- Tests: `pytest` (fast set, < 10 s, each test < 1 s); `MLX_FASTPATH_SLOW=1 pytest -m slow` loads the real model (~30 s, ≤ 9 GB).
- Version: root `VERSION` only; +0.0.1 per commit with a changelog line and tag `v<version>`.

## PC-02: llama.cpp and speech research (RTX 3060 Ti 8 GB, Ryzen 3900X, 32 GB, Linux)
The same approach on a CUDA box, for local models behind agent harnesses. Research only; nothing here is installed by
this package.
- `research/llama_server/`: a llama.cpp fork's server patches (`patches/`, against llama.cpp; MIT, see below):
  context checkpoints at the prompt junction and at natural batch starts (prompt reuse for hybrid DeltaNet models),
  an n-gram drafter that checks the next prompt against the prompt history, a qwen3-coder tool-call parser fix, a
  read-ahead of missed MoE experts (measured: no gain, not used) and `--sleep-mode context` (frees the contexts and
  keeps the model: GPU 7,422 → 2,268 MiB asleep, the conversation kept). Qwen4-35B-A3B runs with the experts in RAM:
  UD-IQ4_XS 62.6 tok/s for one call, 78.8 for four (`results.md`), plus MTP, n-gram, KV, quant and slot studies.
  The scripts there are a record of what ran on that machine, not tools to run as is: hosts, paths and the user are
  placeholders (older ones still name `/opt/llama` and `~/fp-bench`, the earlier install), and they use `sudo
  systemd-run`, stop and kill processes, drop the page cache and start llama-server on `0.0.0.0` without an API key.
  Read a script before running any of it.
- `research/speech/`: Breeze-TTS-2.cpp (text to speech) on the same GPU. Stacking the depth decoder's q, k and v
  weights (`BREEZE_DEPTH_QKV=1`) gives byte-identical logits and RTF 2.77 → 2.85×; a fused CUDA attention kernel was
  dropped after a KL-divergence gate fixed before its run (`results.md`, `patches/`, Apache-2.0, see below).
- "NAR" in these notes is a private narrator app whose prompts were one test workload; its prompts and outputs are
  not included (its rows keep their numbers and a hash of the text).

## Research notes
`research/` is a lab notebook: scripts, raw results (`*.jsonl`, `*.out`, `*.log`) and write-ups
(`results.md`, `verdict.md`, `report.md`) per batch, kept as they were run. In this public copy:
- Model paths point to `$MLX_MODELS` (default `~/models`); in logs and results, `<repo>`, `<venv>`,
  `<staging>`, `<data>`, `<tmp>` and `<pytest-tmp>` stand for local folders. On PC-02, `<pc>` is the data
  mount (its drives keep their names), `<app>` another app's folder, `<host>` the machine and `<user>` / `$USER` the
  account.
- Left out: the prompt corpora (`prompts*.json`), generated texts (`*_texts.json`, apart from the Gemma check texts in `research/kmic68/exp/`), run plans and launch
  scripts, research lane notes, environment freezes and a raw power log; from the PC-02 work, the run
  transcripts (prompts and outputs), research lane notes and audit briefs, deploy scripts, a raw MoE trace and
  notes on coordinating the GPU with another app. Some write-ups still name these files. Regenerate prompts with the
  `make_prompts*.py` scripts; their source text differs from the original, so token counts will too.
- `research/loop/` trains and scores on the repo's research notes (`doc_split.txt`); some listed notes (run plans,
  lane notes) are not in this copy, so its notes-based numbers (TEST-A) cannot be re-run exactly from here. The
  WikiText-2 numbers (TEST-B) can.

## Related
- Two optiq 0.8.5 issues found here (n-gram + MTP draft-cost pricing, prefill LM head) are described in
  `research/batch5/results.md`; `mlx_fastpath/draft.py` and `prefill.py` hold the runtime fixes.
- [brjen/optiq-mtp-fix](https://github.com/brjen/optiq-mtp-fix) first proposed running the LM head on the last
  prefill chunk only (optiq 0.4.25).

## License
MIT (see `LICENSE`). Models keep their own licences.
Third-party code, patches and data: see `THIRD_PARTY_NOTICES.md`.
- `research/llama_server/patches/` are changes to llama.cpp / ggml (MIT, Copyright (c) 2023-2026 The ggml
  authors); applied to llama.cpp, its licence applies.
- `research/speech/patches/` are changes to Breeze-TTS-2.cpp, which is licensed under the Apache License 2.0; those
  patches are under the Apache License 2.0 too. Each patch states what it changes (`Subject:` and body); `0002`
  and `0004` change its ggml submodule (MIT) instead.

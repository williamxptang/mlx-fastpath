# PromptCache v2 on the M5: shared-start benchmark (2026-12-06)

Apple M5 24 GB, macOS 26.6.2, mlx 0.32.4 / mlx-lm 0.32.2 / optiq 0.8.5 / oMLX 0.8.5. Model `Qwen3.5-2B-oQ4e-mtp`
(oQ4e build, MTP head embedded); fastpath MTP depth 2. Scenarios `scen.py`, 5 rounds each, 32 new tokens, greedy:
- `new4k`: a new 4k prompt that differs from every stored one at token ~7 (nothing to reuse),
- `doc4k` / `doc16k`: the same 4k / 16k document, a new question each round,
- `sys`: a fixed ~1.5k-token system message, a new question on a new 500-token excerpt each round.
Stacks: fastpath 0.1.8 PromptCache (1.5 GB budget), fastpath 0.1.8 without cache, fastpath 0.1.7 PromptCache, mlx-lm
server (`--prompt-cache-bytes 1GB`), oMLX (its own paged/SSD prefix cache). All at `taskpolicy -b nice -n 10`
(house rule on the M5: efficiency-core priority for CPU work), one stack at a time; no watchdog kill, swap flat,
peak ≤ 4.8 GB. Code measured: 0.1.8 (0.1.9-0.1.11 change only rare checkpoint-spacing cases and text). Raw
`results.jsonl`; scripts in this folder (paths are the staging machine's).

TTFT (s): median of rounds 1-4 [range]; round 0 is the cold first request.

| Scenario | fastpath 0.1.8 cache | fastpath no cache | fastpath 0.1.7 cache | mlx-lm server | oMLX |
|---|---|---|---|---|---|
| new4k | 1.080 [1.071-1.111] | **1.044** [1.040-1.056] | 1.137 [1.120-1.142] | 1.321 | 1.700 |
| doc4k | 0.315 [0.310-0.318] | 1.027 | 1.085 | 1.246 | **0.180** [0.158-0.255] |
| doc16k | 0.382 [0.341-0.450] | 4.438 | 4.508 | 5.214 | **0.210** [0.207-1.214] |
| sys | **0.200** [0.196-0.202] | 0.528 | 0.212 | 0.240 | 0.273 |

Decode (tok/s, median): fastpath 64.9-81.5, mlx-lm 56.1-63.6, oMLX 49.8-59.4 (32-token answers; MTP depth 2).

Against the plan's pass condition:
- Shared start: clearly faster than no cache (doc4k 3.3x, doc16k 11.6x, sys 2.6x) and than mlx-lm. **Slower than oMLX
  on doc4k / doc16k**: fastpath reuses up to the last prefill-block boundary the stored prompt holds (3,072 of a ~4,003
  shared prefix; 15,360 of ~16,003) and re-prefills the rest; oMLX stores a checkpoint where a new prompt leaves a
  stored one ("its prefill stops there to keep a shared tail", oMLX log) and reuses up to ~4,003 from round 2 on.
- No shared start: **+0.036 s (+3.4 %) vs no cache, outside the noise ranges** (fails "never slower beyond noise" by
  a small margin). 0.1.7 was +0.093 s here; the remaining cost is the extra checkpoint saves and prefill splits.
- Fixed system prompt: fastest of all stacks.

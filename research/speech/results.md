# Speech on PC-02: which M5 tricks Breeze-TTS-2.cpp and the ASR need (Plan 4 part D), 2026-12-09

Owner: "add these ports to current plan, then go". Source of the tricks: `research/kmic68/research/261118-transferable-ideas/`
(report.md E1, E2, E7, E9 and the launch-fusion row). PC-02's speech stack (the read-aloud app's deployment, read-only here):
read-aloud = Breeze-TTS-2.cpp at `155e608` (HoppouAI, ggml with CUDA, `EVO/llama.cpp/speech/Breeze-TTS-2.cpp`, built
2026-12-09 12:16 with `GGML_CUDA_GRAPHS=ON`, sm_86), q8_0 GGUF; dictation = Qwen3-ASR-1.7B Q8_0 on llama.cpp on the CPU
(the read-aloud app runs dictation on the CPU, never on the GPU).

## D1: what the code already does (read at 155e608)

| M5 trick | Breeze-TTS-2.cpp | where |
|---|---|---|
| Fewer GPU→CPU waits per frame (MLX Breeze: 15 `.item()` per frame) | **already done** for normal speech: the 15 depth codebooks, the CFG mix and the sampling (Gumbel-max over the top k) run as one cached graph, one readback per frame. A per-codebook fallback (one graph and one readback per codebook) runs only with `top_p < 1`, `top_k > 256` or forced codes (voice conversion); the defaults are top_p 1.0, top_k 50 | `src/depth_decoder.cpp:135-223, 289-340, 233-236`; `src/config.cpp:24-26` |
| CFG as one batch (M5: 1.8× → 1.05× CFG cost) | **already done**: the conditional and unconditional rows run as one batch in the backbone and the depth decoder | `src/generation.cpp:288-302`; `src/depth_decoder.cpp:135-218` |
| Launch overhead → CUDA graphs (M5 analog: command-buffer limits, 0 gain on Qwen3-ASR-0.6B) | **partly**: the depth graph is built once and replayed, so ggml captures it; the backbone graph is rebuilt every frame and its KV views grow by one position per step, so ggml's CUDA-graph warm-up never completes (each frame's graph differs from the last) and the backbone never runs as a graph. The audio-embed and vocoder graphs are rebuilt per call too | `src/common.cpp:103-119`; `src/backbone.cpp:76-77, 96, 129`; ggml `ggml-cuda.cu:4246-4290` |
| Fused small kernels (gate+up+SwiGLU, norm+mul) | **partly, by ggml**: this ggml fuses gate/up matvecs with the SwiGLU when there is one column (rows = 1: no CFG) and RMS-norm with its multiply. Attention is five ops per layer (`mul_mat`, `soft_max`, a `cont` of V, `mul_mat`, `cont`) and Q, K, V are three matvecs | ggml `ggml-cuda.cu:1666-1810, 3025-3115`; `src/common.cpp:140-163` |
| int8 for prefill / the ASR encoder (M5 TensorOps) | **not applicable** here: ggml's quantized matmuls already use int8 dot products on CUDA; the ASR runs on the CPU (Zen 2, AVX2), where llama.cpp's Q8_0 path is already int8 | the dictation server is built from `EVO/llama.cpp/source` (`speech/llama-build/CMakeCache.txt`: `CMAKE_HOME_DIRECTORY`, `GGML_NATIVE=ON`); `ggml/src/ggml-cpu/arch/x86/quants.c:1437` `ggml_vec_dot_q8_0_q8_0`, AVX2 branch `:1454`, products by `mul_sum_i8_pairs_float` (`:1465`), i.e. `_mm256_maddubs_epi16` (`:116`) |

## D2: where a frame's time goes (`breeze_timings.py`, `runs/`)

The read-aloud app's `build/breeze-cli`, read-only, seed 42, voices rose and tom, the read-aloud app's bench texts; per frame = 80 ms of audio.

| build | backbone ms/frame | depth decoder ms/frame | vocoder ms/frame | real-time factor (decode) |
|---|---|---|---|---|
| q8_0 (12 runs: en-short and en-long × 2 voices × 3) | 6.3–7.2 | **20.3–21.3** | 1.5–2.9 | 2.63–2.78 |
| f16 (en-short, 4 runs, median) | 9.4 | 32.5 | 2.6 | 1.80 |
| q8_0 (same, median) | 6.4 | 21.1 | 2.4 | 2.67 |
| q4_k (same, median) | 4.7 | 18.2 | 2.4 | 3.16 |

(the read-aloud app's `tts_bench.py` on the same builds: 1.8 / 2.7 / 3.1×; its record copied as `runs/readaloud-tts-gpu.jsonl`.) First audio 0.82–1.11 s (q8_0).

- **The depth decoder is the cost, not the backbone.** It is not the "100M" model the M5 study assumed: 12 layers,
  hidden 1024, 8 query and 2 KV heads of 128, FFN 8192 (`src/config.cpp:55-60`): about 340M weights read per codebook
  step, 15 steps per frame. Reading those alone at 448 GB/s takes ~23 / 12 / 6 ms per frame for f16 / q8_0 / q4_k;
  measured 32.5 / 21.1 / 18.2. Halving the bytes (q8_0 → q4_k) saves only 3 ms: some 10–12 ms of the depth decoder's
  time is not weight reading. By the graph's code that is ~20 small kernels per layer × 12 layers × 15 steps ≈ 3,600
  kernels per frame (inferred, not profiled: no GPU profiler on PC-02). *Later measured (D3, the fused kernel): those
  small kernels cost only ~0.6 µs each inside a CUDA graph, so launches are not the gap; what it is was not measured
  (see "What is left is not explained" in D3).*
- **Per frame, measured** (2026-12-10, a measurement-only build of the fork: `patches/0003-measure-graph-counts.patch`
  counts every graph compute and GPU→CPU read and prints them with `--timings`; `patches/0004-measure-ggml-cuda-graph-trace.patch`
  makes ggml print one line per CUDA-graph call with `BREEZE_GRAPH_TRACE=1`: graph key, node count, warm-up state,
  whether the graph changed and its first changed node. q8_0, rose, seed 42, base and fused kernel. The shipped fork
  and its build were put back after, without these lines.)
  - **Computes and reads:** en-long 3.06 graph computes and 4.10 GPU reads per frame (base 539 and 545 frames, fused
    kernel 503 and 509, in two runs each); en-short 3.24–3.27 and 4.54–4.63 (51 and 59 frames), the vocoder's flushes
    weighing more on few frames (`runs/counts-{base,attn}.log`, the `counts:` line of `runs/trace-*.log`). This
    matches the code to within 1 % (line numbers at 155e608): per frame the depth graph (`src/depth_decoder.cpp:333`), the audio embedding
    (`src/backbone.cpp:44`) and the backbone (`:116`, or `:145` for several rows), with 4 reads (the codes
    `depth_decoder.cpp:335`, the embedding `backbone.cpp:45`, the backbone's hidden state and logits `:119-120` /
    `:147-148`), plus one compute and one read per vocoder flush (`src/codec_decoder.cpp:58-60`): for en-long base
    3 × 545 + 28 = 1,663 computes and 4 × 545 + 28 = 2,208 reads expected, 1,669 and 2,232 measured; the 6 and 24 over are
    not identified (one-off work such as the prompt and the reference audio is a likely place). The waits' own time
    was not measured; with four per ~29 ms frame they are unlikely to be the cost (an inference).
  - **Which graphs run as CUDA graphs** (`runs/trace-summary.txt`, made by `trace_summary.py` from `runs/trace-*.log`;
    a call runs as a CUDA graph exactly when its graph did not change since the last call with its key, the call that
    completes warm-up included; graphs told apart by node count, and by how often they run):

    | graph (node count) | calls in en-long base / fused | run as a CUDA graph | why |
    |---|---|---|---|
    | depth frame graph (5,750 base; 2,714 fused kernel) | 545 / 509, one per frame | all but the first call (544 / 508) | built once and replayed: nothing changes, warm-up completes on the second call |
    | backbone (1,069) | 546 / 510, one per frame | never | every call changed: at node 7, a VIEW, the growing key/value view (513 / 480); at node 0 under a key reused from another graph (17 / 15); or nothing compared, a new key or node count (16 / 15) |
    | 6-node graph, about one per frame (by size and count most likely the audio embedding) | 520 / 486 | 486 / 466 | rebuilt per frame but identical, so a key reused at the same address replays |
    | 1,162-node graph, by count the vocoder flushes (27 / 25 calls, 28 / 26 flushes) | 27 / 25 | 15 / 14 | repeats once the flush size stops growing |
    | one-off graphs (967, 398, 1,130 nodes) | 4 / 4 | never | run once or twice |

    The trace saw 1,642 of the run's 1,669 computes (base, en-long); the other 27 did not reach ggml's CUDA-graph check
    and were not identified. The names of the 6-node and 1,162-node graphs are inferred from size and call count. The
    depth row is certain: the depth graph's node counts are those `BREEZE_GRAPH_STATS` prints for it (2,714 with the fused kernel
    in `runs/graph-stats-cuda.txt`, a CUDA build; 5,750 base in `runs/graph-stats-cpu.txt`, a CPU build of the same graph,
    which the CUDA trace shows at the same size; the D3 op counts, 2,550 and 4,326, leave
    out views and reshapes). The backbone row is near certain: the one large graph run once per frame besides the depth
    graph, failing at the view of its growing cache. So the D1 row above holds: after its first call the depth graph
    runs as a CUDA graph every frame; the backbone never does.
  - **The earlier count from ggml's own log** (en-short, `runs/cudagraph-{base,attn}.log`: 9 "warmup complete" lines
    per run, 0 "reset") counted warm-ups, not launches; a graph whose key is reused completes warm-up again. Its
    reading that the captures were the depth graph and the vocoder's, and none the backbone's, is now measured: the
    depth graph and the vocoder's repeating flushes are captured, and so is the small per-frame graph, which it missed.
    ggml logs a reset only for a graph that had completed warm-up and then changed (ggml `ggml-cuda.cu:4276-4279`).
- **CUDA graphs:** `GGML_CUDA_DISABLE_GRAPHS=1` (en-short, 4 runs each): depth 23.1 → 21.2 ms with graphs (they are
  in use there), backbone 6.2 vs 6.4 ms (not in use; slightly slower with them enabled, the failed warm-ups). So the
  backbone's per-frame rebuild is worth well under 1 ms of a ~29 ms frame.

## What is left to port (D3 candidates), by expected value
1. **Depth decoder attention as one fused kernel** (`ggml_flash_attn_ext` instead of five ops per layer, × 180 layer
   steps per frame) and **Q/K/V as one matvec** (weights merged at load): fewer kernels where the time goes.
   Expected a few ms per frame; numerics change (fused attention accumulates differently), so it needs the D5
   accuracy gate, not bit equality.
2. **A fixed KV buffer in the depth graph** instead of `ggml_concat` growing per step (copies grow with the step).
3. **Backbone graph made shape-stable** (full-size cache view with a mask, built once) so CUDA graphs capture it:
   < 1 ms per frame by the check above.
4. Bytes: a mixed quant (depth decoder at 4–5 bits, the rest at q8_0) would trade quality for ~3 ms; not a port
   from the M5 list, and the read-aloud app chose q8_0: owner's and the read-aloud app's call, with the round-trip CER gate.

ASR (D4): nothing from the M5 list applies to the CPU path (no GPU launches, int8 already used); not measured.

## D3: two depth-decoder changes, measured (`run-breeze-d3.sh`, `runs/d3.*`), 2026-12-09

(This run's binary was built from the working tree before its commit: `d3.result` says "155e608 + 4 changed files";
that code became commit `000ac73` unchanged.)

Own clone `EVO/llama.cpp/speech/Breeze-TTS-2.cpp-fp`, branch `fp-speech` (commit `000ac73` on 155e608,
`patches/0001-depth-decoder-breeze.patch` (its first commit)), build folder `build-fp`, same flags as the read-aloud app's build; the read-aloud app's checkout, build
and server untouched. Both changes sit behind switches, so one binary runs all four configs (q8_0, seed 42,
rose and tom × en-short and en-long × 2 runs; median ms per frame):

| config | depth decoder (long / short) | backbone | real-time factor, decode (long / short) |
|---|---|---|---|
| base | 20.30 / 21.25 | 7.13 / 6.45 | 2.77 / 2.63 |
| `BREEZE_DEPTH_FA=1`: one fused attention kernel per layer (`ggml_flash_attn_ext`, f32 accumulation) | 20.18 / 21.01 | 7.12 / 6.44 | 2.78 / 2.67 |
| `BREEZE_DEPTH_QKV=1`: q, k, v weights stacked at load, one matvec | 19.42 / 20.25 | 7.12 / 6.42 | 2.85 / 2.74 |
| both | **19.29 / 20.04** | 7.12 / 6.45 | **2.87 / 2.76** |

- **The Q/K/V merge saves ~0.9 ms per frame (4 %).** It removes 2 of ~20 kernels per layer, 360 per frame: about
  2.5 µs per kernel. *(Later shown to be the price of two small matvecs, not of launches: see the fused kernel below.)*
  It computes the same rows of the same products (q8_0 rows stored one after another), so it changes no numbers by
  construction; not shown by audio comparison (next point), but by the D5 KLD gate: byte-identical logits. Cost: it keeps the original q, k and v weights and adds the
  stacked copy, ~1.6 MB per layer in q8_0, ~20 MB of VRAM for 12 layers.
- **Outside run-to-run noise:** the depth decoder's ms per frame across runs (min–max; texts pooled into long and short):
  base 20.27–20.35 (long) / 20.81–21.28 (short) and fused kernel 18.51–18.54 / 18.96–19.30, from `runs/d3b.jsonl`
  (2 voices × 2 runs per text, binary from fork `000ac73`'s tree) and `runs/q1.jsonl` (2 voices × 3 runs per text, 5
  texts, fork `091c484`: the same depth-decoder code); merged q/k/v 19.40–19.44 / 20.20–20.32 from `runs/d3b.jsonl`
  only (4 runs per length). The ranges do not overlap. On long texts each step is more than 10× the
  spread; on short texts only about 2× (base spans 0.47 ms, the merge saves ~0.9), and the merge's own range rests on
  4 runs.
- The merge's own check: Breeze's depth test runs the fused frame graph with `merged_qkv` set against the stepped
  plain ops (codes within the top 1, CPU and GPU, both head layouts); the near-tie allowance applies only when the
  fused kernel is on (`fused.opt.one_attn`), so this run is held to the strict check (the logs show the test as a
  whole, not per option); it was not run through the round-trip CER on its
  own (the fused kernel, which includes it, was).
- **Fused attention saves almost nothing (0.1–0.2 ms).** With f32 keys and values the CUDA kernel converts them to
  f16 itself (extra work inside the op), and the attention spans at most 16 positions: the five small ops it
  replaces were cheap. Not worth its numeric change.
- **Breeze is not repeatable on the GPU at a fixed seed:** the same voice, text and seed gave different audio and
  frame counts between runs of the unchanged path (base en-long, both voices, d3 and d3b: 494–598 frames). So no change here can be checked
  by equal audio; a change that alters numbers needs the round-trip CER gate (D5) *(later: the KLD gate, "D5: the KLD
  gate")*.
- What the kernel count seemed to imply (superseded by the fused kernel's measurement below): at ~2.5 µs per kernel,
  ~3,600 kernels per frame would be ~9 ms of the depth decoder's ~20 ms, reachable only with a fused kernel.

## D3, the fused kernel: rotation, cache write and attention in one CUDA kernel (owner: "Try a fused kernel"), 2026-12-09

The op count first (`BREEZE_GRAPH_STATS=1`, the fused frame graph on q8_0, rows 1; `runs/graph-stats-cpu.txt`): 4,326
computing nodes per frame (3,966 with the q/k/v merge): 1,650 matmuls (1,290 merged), 390 MUL, 375 RMS_NORM, 375 ADD, 390 CONT, 360 ROPE,
351 CONCAT, 180 SOFT_MAX, 180 GLU, and the sampling. ggml's CUDA backend already fuses RMS_NORM+MUL and the gate/up
matvecs with the GLU at one column. Per layer step the attention took 9 kernels: two ropes, two concats of the
growing keys and values, the q·k matmul, the softmax, two copies and the attention·v matmul.

`GGML_OP_DEPTH_ATTN` (`patches/0002-ggml-depth-attn.patch`, ggml branch `fp-speech` commit `d5bf3ae`, in the fork's
`third_party/ggml`) does those 9 in one launch: one block per (head, token), one thread per element; it rotates q and
k as ggml's NEOX rope with frequency factors does, writes the step's k and v into a per-graph cache (one block per kv
head), and attends over the branch's earlier positions (at most 16) in f32. CUDA only: the CPU backend declines it,
and Breeze uses it only when `BREEZE_DEPTH_ATTN=1` and the backend says it can run the op for the model's shape (asked
with a dummy node; it implies the q/k/v merge). Breeze side: `DepthOptions`
(`patches/0001-depth-decoder-breeze.patch`, fork commits `000ac73`..`8d3db28` on 155e608); the flash-attention option
was dropped (no gain, and ggml's CUDA attention has no kernel for the test model's head size 32).

- Correctness: Breeze's own depth test (`tests/depth_replay.cpp`, synthetic model, F32 and Q8_0 weights, at two head
  layouts: 2 query + 1 kv heads of 32, and the shipped model's 8 + 2 of 128):
  - **the kernel against the plain ops** it replaces (rotation with frequency factors, growing keys and values,
    masked attention), every step of a frame, 1 and 2 branches: equal within 1e-3·(1 + |value|) (the outputs are
    below 1, so about 1e-3 absolute; the reference runs through ggml's matmuls, so rounding differs, not values);
  - **the fused frame graph each way** (default, merged q/k/v, one kernel) against the stepped graphs of the plain ops:
    every sampled code within the top k of the reference logits (k 1 and 4, 1 and 2 branches); on CUDA it fails if
    the one-kernel path was not taken. One allowance: with Q8_0 weights the kernel's different rounding can tip a near
    tie (the matvecs quantize their inputs to 8 bits), so there a miss by under 0.5 % of the logit spread passes; it
    happened once (the last codebook, 8 x 128 heads, CFG: a gap of 0.041 on a spread of 15.5), where the
    op-level comparison above holds.
  Passes on CPU and GPU at fork `eb61892` (`runs/depth-test-cpu-4.log`, `runs/depth-test-gpu-4.log`, logs without a
  commit header) and on the GPU at the final `8d3db28`, clean tree (`runs/depth-test-gpu-5.log`); at `8d3db28` the
  CPU test passed too, in the build after the include fix (its log was not kept). Eight broken kernels each fail it with a failed
  check (exit 1, no crash or timeout), after the unmutated test passed in the same run (`mutate-depth-attn.sh`,
  `runs/mutate-depth-attn.result` at `8d3db28`; `runs/mutate-depth-attn-eb61892.result` the same at `eb61892`, from the script's earlier version without the
  "unmutated" check; that run started in the same command, the same second, as the `eb61892` commit): no cache write, q at the next position, this step's v
  read from the k slot, the wrong kv group, a token's own position left out, the branch ignored, the frequency factors
  ignored, no attention scale; the restored kernel passes and equals its commit. On CUDA the
  one-kernel frame graph computes 2,550 nodes instead of 4,326 (`runs/graph-stats-cuda.txt`: 180 `DEPTH_ATTN` in place
  of the ropes, concats, softmaxes, copies and the two attention matmuls). (A first run of these eight was void:
  the real-layout codes check failed on the good kernel, the near tie above, so every mutant "failed"; it is kept on
  PC-02 in `runs/speech/void/`.) Not covered: numeric drift below the 1e-3 tolerance, and shapes other than these two.
- Speed (`run-breeze-d3.sh`, RUN=d3b, `runs/d3b.*`; median ms per frame of the depth decoder, long / short text).
  This run's binary was built from an uncommitted tree (`d3b.result`: "000ac73 + 6 changed files", the code of
  `091c484` before its commit); the D5 run at the clean commit `091c484` gave the same figures (20.31 → 18.52 and
  21.14 → 19.07 ms):

| config | depth decoder | real-time factor, decode |
|---|---|---|
| base | 20.29 / 21.18 | 2.77 / 2.66 |
| merged q/k/v | 19.43 / 20.29 | 2.85 / 2.74 |
| one kernel (with the merge) | **18.54 / 19.07** | **2.95 / 2.86** |

- *Later dropped: the fused kernel fails the D5 KLD gate (section "D5: the KLD gate" below); the merge passes.*
- **The fused kernel saves ~0.9 ms per frame more**: 9 kernels → 1 per layer step is 1,440 fewer launches, so about
  0.6 µs each. Small ops inside a CUDA graph are cheap; the 2.5 µs per kernel read from the q/k/v merge was the price
  of the two small matvecs, not of a launch. Both changes together: +6.5 % (2.77× → 2.95× real time on long text).
- **What is left is not explained.** Launches are not it (the kernel removed 1,440 of them for 0.9 ms). Reading the
  weights at a realistic ~75 % of 448 GB/s would take ~16 ms per frame (~361 MB per step in q8_0 × 15), against
  18.5 ms now; but D2's q8_0 → q4_k step halved the bytes and saved only 3 of 21 ms, so a large part (~10 ms by that
  comparison) does not scale with bytes either. Candidates, none measured: how well the small matvecs and the
  k-quant decoding use the bandwidth at batch 1, the per-step sampling and the cache copies. It would take a GPU
  profiler (none on PC-02) to tell.
- Quality: see D5 below.

## D5: does the fused kernel speak as clearly? Round-trip CER (owner: "Check quality first"), 2026-12-09

`run-breeze-quality.sh` (RUN=q1, `runs/q1*`): the fork's breeze-cli built from the code of `091c484` (built 23 s before
that commit was made; the run found the tree unchanged against it, which shows the source, not the binary, matched;
ggml `f937cae`) wrote the read-aloud app's 5 texts ×
2 voices × 3 runs (seed 42, q8_0) for base and for the fused kernel (`BREEZE_DEPTH_ATTN=1`), 60 samples, none failed;
`breeze_roundtrip.py` transcribed them as the read-aloud app's `tts_roundtrip.py` does (its `asr_bench.py`, imported read-only:
Qwen3-ASR-1.7B Q8_0 on the GPU, language auto, its normalisation and character edit distance). The rule, fixed before
the run: pooled CER at most base's + max(0.5 point, the spread of base's runs).

| config | pooled CER | per run | en-short | zh-short | mixed | en-long | zh-long |
|---|---|---|---|---|---|---|---|
| base | 1.99 % | 0.87 / 1.36 / 3.75 % | 0 % | 2.90 % | 31.7 % | 0.51 % | 1.00 % |
| fused kernel | **1.05 %** (limit 4.87 %: **passes**) | 1.03 / 1.36 / 0.76 % | 0 % | 0 % | 5.42 % | 0.84 % | 1.25 % |

- The fused kernel passes *(this CER check; it later fails the KLD gate, section "D5: the KLD gate")*. Its lower pooled CER is not a win: base's is driven by the code-switched "mixed" sentence,
  where one rose sample came out as English nonsense (59 errors in 40 characters) and another garbled; that is
  Breeze's own variance on code-switching, seen on the unchanged path.
- **What the gate can see:** the limit (4.87 %) is wide because base's own spread is wide (one noisy text), so a loss
  below ~3 points would pass unseen. Without the "mixed" sentence the two are 34 vs 45 character errors in 5,280
  (0.64 % vs 0.85 %): the fused kernel is 0.2 points higher, 11 errors on a count whose run-to-run noise alone is
  about ±9 (√79), so about one standard deviation, not significant at 3 runs (en-long 18 vs 30 of 3,564, zh-long 12 vs
  15 of 1,200, the short texts 4 vs 0). Fair reading: no loss detectable at this resolution; a small one (a few tenths
  of a point) is not ruled out, and more runs would be needed to rule it out.
- Speed in the same run (median, decode): depth decoder 20.31 → 18.52 ms per frame on the long texts, 21.14 → 19.07 on
  the short; real-time factor 2.77 → 2.95 and 2.67 → 2.87, as in D3.
- From the measured state to the shipped one (Breeze `8d3db28`, ggml `d5bf3ae`; `runs/fork-diff-since-measured.txt`):
  the kernel files are byte-identical; ggml moved a comment in `ggml.h`; Breeze's library code changed in three places,
  none on the measured path: the check that decides whether the kernel is used (the same answer on CUDA), a fallback to
  the three matvecs when the stacked q/k/v buffer cannot be allocated (it was allocated), and `BREEZE_GRAPH_STATS` read
  like the other switches (off in the runs).
- Not covered: voice similarity and prosody (CER measures words only), and listening. The plan's D5 named a KLD of the
  token distributions; it was not built (the fused graph samples on the GPU and returns codes only); the round-trip
  CER was the substitute gate until the KLD gate below was built and run (2026-12-10): the owner was asked "Run the round-trip quality check next, or audit and merge as
  is?" and answered "Check quality first", which approves running that check; dropping the KLD was never put to the
  owner, so it has no explicit approval. The plan's listening gate was not run: no one listened to the samples. `breeze_roundtrip.py`'s transcription
  path (`transcribe()`) runs only on PC-02 and has no test here; its verdict logic, its isolated import of the texts
  and the run script's quoting do. After branch audit round 2 (the tool's texts import broke under `python -I`: the
  version that made the verdict above predates it) the final tool was run again on the same 60 samples: the same
  verdict to the last digit (`runs/q1-final-verdict.json`, `runs/q1-final-roundtrip.jsonl`), and it wrote nothing into
  the read-aloud app's folder (its `__pycache__` files date from the read-aloud app's own runs earlier that day).

## D5: the KLD gate (owner: "Build the KLD gate"), 2026-12-10
The plan's gate for a change that is not bit-identical: "KLD of the token distributions vs the baseline on a pinned
text set" (D5), with a control to size it (report.md E7). The round-trip CER above stands in its place until this runs. *(It has run: results below.)*

**The kit** (fork commits `5287e63`, which the run used, and `d924fbd`, which changes only the depth test and the tool's
argument check; `patches/0005-depth-kld-gate-kit.patch` holds both):
- `BREEZE_DEPTH_DUMP=<file>`: the fused depth graph appends every frame it runs: its inputs (the backbone's hidden rows,
  codebook 0, the Gumbel noise, CFG scale and temperature) and the codes it drew.
- `breeze-depth-logits <model.gguf> <frames> <out>`: replays those frames teacher forced under one config
  (`BREEZE_DEPTH_QKV` / `BREEZE_DEPTH_ATTN` as in generation): the dumped codes condition every codebook step, and the
  tool writes each step's sampling logits (after CFG and temperature, before the top-k cut). So every config has a token
  distribution at the same 15 steps of the same frames, under the same conditioning, whatever it would have drawn.
- The depth test checks the kit (at `d924fbd`; one CFG stream, scale 3, temperature 0.5, both head layouts, F32 and
  Q8_0 weights, each option): a dumped frame reads back as the frame that ran (codes, codebook 0, hidden rows, CFG
  scale, temperature); fed the codes it drew, the teacher forced graph's logits pick them again; forced to other codes,
  its logits are the stepped plain ops' logits under those codes, after CFG and temperature (within 1e-3 relative; with
  the fused kernel, which rounds differently and runs only on CUDA, within 1 % of each step's logit spread). It passed on
  the GPU at `5287e63` before the run (`runs/depth-test-gpu-kld.log`) and at `d924fbd` after
  (`runs/depth-test-gpu-kld-2.log`), and on the CPU at `d924fbd` (the unmutated run in `runs/mutate-depth-kld.result`;
  the CPU pass before `5287e63` was committed was not kept). Its frames have one stream (plain, or one CFG pair), so the
  stream index of the forced codes is checked only at stream 0; the gate's corpora are single-stream too.
- With the kit built in and no dump asked for, the production frame graph's node counts are unchanged: 5,750 / 5,390 / 2,714 nodes
  for base / merged q/k/v / fused kernel on CUDA (`runs/graph-stats-kld-kit.txt`), the counts before the kit
  (`runs/graph-stats-cpu.txt`, `runs/graph-stats-cuda.txt`). Planted bugs (`mutate-depth-kld.sh`, CPU, `runs/mutate-depth-kld.result`): 7 of 8
  caught (exit 1): the previous step's code forced, the first step's code at every step, steps written out of order, a
  dump without its codes, a dump with only the first row's hidden state, a replay that ignores the temperature, one that
  ignores the CFG scale. The 8th, ignoring the forced codes altogether, makes ggml abort on the unused input (exit 134):
  a crash, not a caught check.
- `depth_kld.py` compares two logits files position by position: KL(P_ref || P_cand) of the softmax, and the same most
  likely token; `kld_breakdown.py` says where a KLD sits (reported only); `tests/test_speech_depth_kld.py`. Planted bugs
  (`mutate-depth-kld-py.sh`, `runs/mutate-depth-kld-py.result`).

**Corpus (pinned)** *(added after the run: the texts, voices and seed are pinned; the frames come from one live run,
which Breeze cannot repeat exactly (D3), so the frame file on PC-02 and its sha256 are the corpus)*: the frames of one base run (fork, no option) on the read-aloud app's q8_0 GGUF: the read-aloud app's five texts × the two
voices (rose, tom), seed 42, one run each (`run-breeze-kld.sh`).
*(Added after the run:)* breeze-cli runs one plain stream without CFG by default, so the corpus's frames have one row
each (11,328 bytes a frame: 2,048 hidden floats and the rest); this first corpus has no CFG; the second corpus
(below, `--cfg-scale 2.0`) has it, and the depth test checks CFG too.

**Rule, fixed here before the run:**
- Control C = f16 → q8_0 base, both on the same frames: the weight quantization the read-aloud app already ships.
- Noise N = q8_0 base → q8_0 base, run again.
- A candidate X (q8_0 with the merged q/k/v, or with the fused kernel) **passes** when, measured q8_0 base → X: its mean
  KLD ≤ 0.1 × C's mean, its 99th-percentile KLD ≤ C's 99th percentile, and its same-top-token share ≥ C's. It **fails**
  otherwise; the gate is **unresolved** when N's mean is above 0.1 × C's mean (run-to-run noise too large to tell).
- Reported, not gating: f16 → q8_0 with the fused kernel, against C.
- *(Added after the run:)* E7 names an fp32 reference; this gate uses the f16 GGUF as the most precise one there is
  (the checkpoint is published as f16), and measures the candidates against the q8_0 base, as D5 asks.

**Result** (2026-12-10 01:10–01:17, fork `5287e63` with no changed file, CUDA; `runs/k1.result`, `runs/k1-kld.json`;
the corpus: 10 samples, 2,538 frames, 38,070 distributions of 2,051 tokens, `runs/k1-dump.jsonl`; each replay's log
`runs/k1-logits-*.log` shows the options it took; the frames and logits, 28.8 MB + 5 × 312 MB, stay on PC-02 in
`fp-bench/runs/speech/k1-data`). The depth test with the kit's checks passed on the GPU first (`runs/depth-test-gpu-kld.log`).

| q8_0 base → | mean KLD | median | 99 % | 99.9 % | max | same top token | verdict |
|---|---|---|---|---|---|---|---|
| control: f16 → q8_0 base | 6.08e-4 | 5.60e-4 | 1.67e-3 | 2.52e-3 | 8.40e-3 | 97.50 % | (the limits: mean 6.08e-5, 99 % 1.67e-3, top ≥ 97.50 %) |
| noise: q8_0 base again | 0 | 0 | 0 | 0 | 0 | 100 % | resolved (the replay of frozen frames is bit-for-bit repeatable; the backbone's own run-to-run variation, D3, is outside what this gate measures) |
| merged q/k/v | **0** | 0 | 0 | 0 | 0 | 100 % | **PASS** (bit-identical logits) |
| fused kernel | **1.07e-4** | 0 | 6.69e-4 | 9.94e-4 | 1.59e-3 | 99.26 % | **FAIL** (mean above the limit; 99 % and top token pass) |
| f16 → fused kernel (reported) | 6.08e-4 | 5.61e-4 | 1.66e-3 | 2.53e-3 | 8.40e-3 | 97.52 % | — |

- **The merged q/k/v changes nothing**: its logits file is byte-identical to base's (`cmp`, `runs/k1-breakdown.txt`),
  as is base's second run. A reading, not measured: stacking the q8_0 rows keeps each row's dot product and the
  quantization of its input as they were. It needs no gate; its speed-up (D3) stands.
  *(Scope, added in audit: this corpus has no CFG rows; the read-aloud app reads with CFG 2.0 when a line has a mood and bakes
  personas at 4.0, so the merge is gated on a CFG corpus too, below.)*
- **The fused kernel fails the gate as fixed.** Its mean KLD from base is 18 % of the shipped quantization's, not the
  10 % allowed. Where it sits (`runs/k1-breakdown.txt`, `kld_breakdown.py`): the logits differ at 46 % of the positions
  (the rest are identical, hence the median 0), and the KLD grows with the codebook step, 2.7e-6 at the first to 2.8e-4
  at the fifteenth; the shipped quantization's grows too, 2.3e-4 to 9.3e-4. A reading, not measured: the kernel rounds
  differently (f32 attention against the plain ops), and each later step attends over keys and values the kernel wrote
  in the steps before it, so the difference builds up within a frame.
- What the failure does not say: the kernel moves the model no further from f16 (6.0773e-4 against 6.0753e-4, +0.03 %),
  its worst positions stay under the quantization's 99th percentile, its top token agrees with base's more often than
  q8_0's agrees with f16's (the rule's comparison, against different references), and the round-trip CER above found no
  loss it could detect (a loss under its ~3-point resolution is not ruled out). The gate's 10 % was a choice made before the run; by it,
  the kernel does not pass.
- **So, by the plan** (D3: "a KLD/listening gate … else dropped"): the fused kernel is dropped from what this work
  recommends. It stays in the fork, off unless `BREEZE_DEPTH_ATTN=1`; nothing reaches the read-aloud app either way. What is
  recommended: `BREEZE_DEPTH_QKV=1` alone: depth 20.29 → 19.43 ms per frame and real-time factor 2.77 → 2.85 × on
  long text, 2.66 → 2.74 × on short (D3's table, `runs/d3b.jsonl`); the 2.95 × needs the kernel.

**Second corpus, with CFG (declared here before its run, after branch audit round 2 of 2026-12-10):** the same rule,
texts, voices and seed, with `--cfg-scale 2.0` (the read-aloud app's mood setting), so every frame has a conditional and an
unconditional row and the logits are the CFG combination (`run-breeze-kld.sh` with `RUN=k2 CFG=2.0`). A candidate
passes the gate only if it passes on both corpora. *Notes on the rule as coded (`depth_kld.py`, added after the first
run, no effect on it since its noise was 0): an exact tie with a limit passes; an unresolved noise floor takes
precedence over a fail.*

**Result with CFG** (2026-12-10 01:48–01:55, fork `d924fbd` with no changed file, CUDA; `runs/k2.result`,
`runs/k2-kld.json`, `runs/k2-breakdown.txt`; 10 samples, 2,507 frames of two rows, 37,605 distributions,
`runs/k2-dump.jsonl`; the files' sha256 in `runs/k2.result`, the first corpus's on the `k1 sha256:` line of
`runs/k2-breakdown.txt`, computed during the second run; each sum, cut to 16 hex digits, comes before its file name):

| q8_0 base → | mean KLD | median | 99 % | 99.9 % | max | same top token | verdict |
|---|---|---|---|---|---|---|---|
| control: f16 → q8_0 base | 1.80e-3 | 1.67e-3 | 4.82e-3 | 7.20e-3 | 2.34e-2 | 96.00 % | (the limits: mean 1.80e-4, 99 % 4.82e-3, top ≥ 96.00 %) |
| noise: q8_0 base again | 0 | 0 | 0 | 0 | 0 | 100 % | resolved (byte-identical file) |
| merged q/k/v | **0** | 0 | 0 | 0 | 0 | 100 % | **PASS** (byte-identical file, the same sha256 as base) |
| fused kernel | **5.38e-4** | 1.94e-4 | 3.17e-3 | 4.96e-3 | 7.88e-3 | 98.32 % | **FAIL** (mean 30 % of the control's; 99 % and top token pass) |
| f16 → fused kernel (reported) | 1.80e-3 | 1.68e-3 | 4.84e-3 | 7.06e-3 | 2.15e-2 | 95.92 % | — |

- CFG raises the KLDs: the control's roughly triple (mean 6.08e-4 → 1.80e-3), the fused kernel's grow about five-fold
  (mean 1.07e-4 → 5.38e-4, 99 % 6.69e-4 → 3.17e-3), which is why it fails by more here (30 % of the control against
  18 %). The merge stays
  byte-identical, so **it passes on both corpora**: the recommendation `BREEZE_DEPTH_QKV=1` holds for the read-aloud app's plain and
  mood readings. (Not run: CFG 4.0, the read-aloud app's persona baking; the merge's logits are identical at 1.0 and 2.0; that they are at
  any scale is a reading, not measured.)
- The fused kernel fails again, by more: its logits differ at 65 % of the positions, its KLD grows from 1.5e-5 at the
  first codebook step to 1.4e-3 at the fifteenth; with CFG its top token from f16 agrees slightly less often than base's
  (95.92 % against 96.00 %).
- Two limits of the records: `run-breeze-kld.sh` gained its CFG switch and sha256 line after the first run (so
  `runs/k1.result` has neither; the first corpus's sums are on the `k1 sha256:` line of `runs/k2-breakdown.txt`); `depth_kld.py` checks that two
  files hold frames of the same shapes, not that they come from the same corpus (the run script pairs them).
- The kit's planted bugs on the GPU (`GPU=1 mutate-depth-kld.sh`, `runs/mutate-depth-kld-gpu.result`): the same 7 of 8
  caught, the 8th a crash. They all sit in code every option shares, so the first (default) option's check catches them;
  whether the fused kernel's looser 1 %-of-spread bound alone would catch a wrong forced code was not measured.

## The kernel's limits
`GGML_OP_DEPTH_ATTN` handles f32 q/k/v, caches and frequency factors; a head size that is a multiple of 32 and at
most 1,024; at most 64 keys per token (Breeze-TTS-2 uses at most 16: the last step attends over positions 0..15). The CUDA backend declines other shapes, and Breeze then
keeps the plain ops (it asks the backend with a dummy node first); the dummy node itself asserts on a malformed shape
(a head count that does not divide, a cache too small), which Breeze's own config cannot produce. Only the two head
layouts above are tested.

## Known, not fixed (branch audit round 3 nits; harmless on the path used, fixing them would change the binary)
- The fused frame graph's per-graph key/value cache is allocated without a null check (the stacked q/k/v buffer has
  one): on a failed allocation the kernel would write through a null pointer. The cache is a few hundred KB.
- `ggml-cpu.c`'s `GGML_OP_DEPTH_ATTN` case aborts without a `break` after it (no fall-through at run time: the abort
  does not return); a `-Wimplicit-fallthrough` build would warn.

## GPU time
Every GPU run here ran while the read-aloud app's server was stopped, so nothing else used the GPU (the log of
those windows is not published).

## How the plan's D3 and D4 items were closed
- D3.1 fused attention + one q/k/v matvec: the q/k/v merge kept (+4 %; bit-identical logits, D5 KLD gate PASS);
  `ggml_flash_attn_ext` dropped (≈0 gain); then the owner's "Try a fused kernel": `GGML_OP_DEPTH_ATTN` (+3 % more),
  dropped by the D5 KLD gate (mean KLD 18 % of the shipped quantization's, the rule allowed 10 %); it stays in the
  fork, off.
- D3.2 a fixed KV buffer in the depth graph: done inside the fused kernel's path (each frame graph owns a fixed cache
  per layer that the kernel writes; the plain path keeps `ggml_concat`).
- D3.3 the backbone graph made shape-stable: dropped: the CUDA-graph check (D2) put its worth under 1 ms per frame.
- D4 the ASR on the CPU: no lever from the M5 list (no GPU launches there; Q8_0 is already int8 on AVX2); not
  measured.

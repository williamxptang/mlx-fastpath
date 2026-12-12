# Third-party notices

## mlx-optiq (MIT): `mlx_fastpath/assistant.py`
`mlx_fastpath/assistant.py` adapts the drafting loop of mlx-optiq's `assistant_generate_step`
(`optiq.runtime.spec.runtime`, mlx-optiq 0.8.5), which follows Ollama's `mtp.go`. The other modules patch mlx,
mlx-lm and mlx-optiq at runtime and call those packages; `mlx_fastpath/draft.py` also subclasses optiq's
`MtpDrafter` and re-implements its `draft()` and optiq's `measure_draft_cost` (as `safe_draft_cost`) with fixes,
following their structure, so it is covered by this notice too.

```
MIT License

Copyright (c) 2026 Thin Signal

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

THIRD-PARTY CODE

This distribution vendors subsets of third-party projects so that OptiQ can
run them without taking a runtime dependency. Each retains its own license,
included alongside the vendored source:

* optiq/vlm/_mlxvlm/ — a trimmed subset of mlx-vlm v0.6.3
  (https://github.com/Blaizzy/mlx-vlm), MIT License,
  Copyright (c) 2025 Prince Canuma. See optiq/vlm/_mlxvlm/LICENSE.

* optiq/runtime/mtp/ — MTPLX, Copyright 2026 Youssof Altoukhi.
  See optiq/runtime/mtp/LICENSE.MTPLX and optiq/runtime/mtp/NOTICE.MTPLX.
```

The optiq licence above mentions code optiq itself vendors (mlx-vlm, MTPLX); none of that code is in this
repository.

## Ollama (MIT): via mlx-optiq, in `mlx_fastpath/assistant.py`
Ollama's `mtp.go` (https://github.com/ollama/ollama), MIT License, Copyright (c) Ollama. The MIT permission notice
is the same text as above.

## llama.cpp / ggml (MIT): `research/llama_server/patches/`, `research/speech/patches/0002`, `0004`
Patches against llama.cpp (https://github.com/ggml-org/llama.cpp) and the ggml copy inside Breeze-TTS-2.cpp.
`research/llama_server/patches/0004-fp-qwen3-coder-empty-string-arg.patch` backports the fix and test of upstream
llama.cpp pull request #33772 (https://github.com/ggml-org/llama.cpp/pull/33772); the code and test are its upstream
author's. `research/llama_server/fp_plugin.py` adapts llama.cpp's server-test `conftest.py`,
`research/llama_server/upstream_sleep_on_local_model.py` wraps an upstream server test, and
`tests/test_llama_bench.py` copies a few format strings from `tools/server/server-context.cpp`; all MIT, as above.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Breeze-TTS-2.cpp (Apache License 2.0): `research/speech/patches/0001`, `0003`, `0005`
Patches against Breeze-TTS-2.cpp (https://github.com/HoppouAI/Breeze-TTS-2.cpp, read at commit 155e608), which is
licensed under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). These patches are
modifications of that work and are offered under the same licence (whoever applies them and redistributes the result
must mark the changed files as changed, Apache-2.0 section 4(b)); each patch's `Subject:` line and message state
what it changes. The full licence text is in `LICENSES/Apache-2.0.txt`; Breeze-TTS-2.cpp ships no NOTICE file
(checked at 155e608).

## Data and model outputs in `research/`
Each dataset below is under the MIT License with the copyright line given; the MIT permission text is the one under
"Dataset licence text" at the end of this file.
- MATH (https://github.com/hendrycks/math, Copyright (c) 2021 Dan Hendrycks; Hendrycks et al. 2021): one problem
  is used verbatim as a prompt in `research/dflash/make_prompts.py`.
- HumanEval (https://github.com/openai/human-eval, Copyright (c) OpenAI; Chen et al. 2021): the PC-02 run logs
  (`research/llama_server/runs/`) hold its task ids and, inside the logged prompts and model outputs, its function
  signatures and docstrings.
- GSM8K (https://github.com/openai/grade-school-math, Copyright (c) 2021 OpenAI; Cobbe et al. 2021): the PC-02 math
  logs (`research/llama_server/runs/pc02/*math*.jsonl`) hold its task ids, gold answers and model outputs that
  restate the problems; `research/loop/` reads it from a local download (`~/datasets/`).
- LiveCodeBench (https://github.com/LiveCodeBench/LiveCodeBench, MIT License; Jain et al. 2024):
  `research/llama_server/he.py` follows its prompt wording and its hidden-test format; the dataset is not included;
  the logs hold task ids, model code, failure lines and model reasoning that can restate a problem's sample inputs
  (the problems themselves come from LeetCode, AtCoder and Codeforces and keep their owners' terms).
- `research/loop/`: scored and trained with WikiText-2 (CC BY-SA 3.0, not MIT) and GSM8K, read from local downloads
  (`~/datasets/`), not copied here; `gsm_2b.jsonl` holds short Qwen3.5-2B answers to GSM8K problems.
- `research/loop/T1_lowrank_b4-8_a0.1_notes_2b.safetensors`: a small low-rank gate (three F32 tensors) trained on
  Qwen3.5-2B hidden states over this repo's notes; it is not a copy of Qwen weights.
- Logged model outputs (Qwen3.5, Qwen4, Gemma 4, Inkling) appear in run logs; each model keeps its own licence and terms.

## Dataset licence text (MIT)
```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

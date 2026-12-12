#!/bin/bash
# qwen4-server mode "fast" (setup D of the A/B/C/D eval, v0.4.20, at 3 slots: slot test v0.4.21): pinned experts, one
# 96k KV pool shared by 3 slots, MTP depth 2 + n-gram drafting, draft KV q4_0, draft ubatch 256, MoE cache 2024.
# Fastest (vs setup C, the former mode lean: answers +26 %, edits +56 %, agent prompts -43 %; 60k prompt 97 s; 3 calls at once ~72 tok/s total),
# same quality; leaves ~3.1 GB RAM free; the 3 slots' conversations together stay under 96k tokens.
# Model: UD-IQ4_XS since v0.4.36 (owner 2026-12-09: "Switch to XS, but keep XL in ai folder as backup"; full eval
# run-qwen4-iq4-eval.sh: ties or leads UD-Q4_K_XL on HumanEval, GSM8K and tool calls, trails on hard LiveCodeBench,
# faster). The numbers above were measured on UD-Q4_K_XL, the backup in AI/LLM.
# Switch with qwen4-mode. Extra args are appended (a later scalar flag wins).
exec <pc>/EVO/llama.cpp/source/build-fp/bin/llama-server -m "<pc>/Sabrent/AI/LLM/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --host 0.0.0.0 --port 8080 -ngl 99 --cpu-moe -np 3 -fa on --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 \
  -b 2048 -ub 1024 --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --moe-cache-cpu-share 0.9 \
  -kvu -c 98304 --load-mode none --cache-ram 1024 -ctxcp 8 --spec-type draft-mtp,ngram-map-k -ctkd q4_0 -ctvd q4_0 \
  --spec-draft-n-max 2 --spec-draft-n-ubatch 256 --moe-cache-mib 2024 "$@"

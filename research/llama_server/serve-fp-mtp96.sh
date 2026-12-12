#!/bin/bash
# usage: serve-fp-mtp96.sh <model.gguf> [extra args...]
# serve-fp-mtp96.sh (2026-12-08): setup D of the A/B/C/D eval (v0.4.20). As serve-fp-mtp.sh, plus one shared 96k KV pool
# for both slots (-kvu -c 98304), pinned experts (--load-mode none), MTP draft KV q4_0, draft ubatch 256, MoE cache 2024,
# and RAM safeguards: saved-prompt cache 1 GB, at most 8 checkpoints per slot. Use with UD-Q4_K_XL-mtp1207.
# Same quality as serve-fp-mtp.sh (HumanEval 37 vs 38 / 41, GSM8K 47 vs 46 / 51, OpenCode edits 6 / 6); answers +26 %,
# edits +56 %, agent prompts -43 %. Leaves ~3.7 GB RAM free. Two slots together must stay under 96k tokens.
M="$1"; shift
exec /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M" --host 0.0.0.0 --port 8080 -ngl 99 --cpu-moe -np 2 -fa on \
  --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 -b 2048 -ub 1024 --checkpoint-junction-min 512 \
  --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --moe-cache-cpu-share 0.9 -kvu -c 98304 --load-mode none --cache-ram 1024 \
  -ctxcp 8 --spec-type draft-mtp,ngram-map-k -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 2 --spec-draft-n-ubatch 256 \
  --moe-cache-mib 2024 "$@"

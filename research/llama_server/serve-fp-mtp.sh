#!/bin/bash
# usage: serve-fp-mtp.sh <model.gguf> [extra args...]
# As serve.sh, with the fastpath build (Patch A + A2, llama.cpp branch fp-checkpoints) and the measured Qwen4 settings
# serve-fp-mtp.sh (2026-12-08): as serve-fp.sh plus MTP drafting with the 2026-12-07 MTP head, depth 2, ahead of the n-gram drafter;
# use with UD-Q4_K_XL-mtp1207 and --moe-cache-mib 1500 (MTP KV + buffers come out of the MoE cache). Decode +10-27 % (v0.4.17).
# (mlx-fastpath research/llama_server/results.md, v0.4.9): -ub 1024, saved-prompt cache 2 GB, checkpoints every 2048, q8_0 KV (decode +22-30 %, KL 0.012 vs f16, v0.4.10), ngram-map-k drafting (edits 2.6x, chat/code unchanged, v0.4.11), 90 % of MoE cache misses computed on the CPU (decode +35-50 %, v0.4.12).
M="$1"; shift
exec /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M" --host 0.0.0.0 --port 8080 -ngl 99 --cpu-moe -c 131072 -np 2 -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 -b 2048 -ub 1024 --cache-ram 2048 --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp,ngram-map-k -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 2 --moe-cache-cpu-share 0.9 "$@"

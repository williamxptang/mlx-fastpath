#!/bin/bash
# Patch A (build-fp) with both options on, same scenarios as run-baselines.sh -> runs/patch-e2b.jsonl, runs/patch-0.8b.jsonl
set -u; cd ~/fp-bench
L=<pc>/Data/AI/LLM
serve() {  # model.gguf [extra args]
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 2
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=12G -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$1" --host 0.0.0.0 --port 8081 -ngl 99 -c 131072 -np 2 \
    -fa on --jinja -t 12 -lv 4 --checkpoint-junction-min 512 --checkpoint-every 2048 "${@:2}"
  for i in $(seq 1 120); do curl -sf localhost:8081/health >/dev/null && return 0; sleep 1; done; return 1
}
run() {  # tag
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/$1.jsonl --tag $1 --rounds 6 --unit fp-bench \
    --corpus "corpus/**/*.md" --nar-calls nar-calls
}
serve $L/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-UD-Q4_K_XL.gguf -ot per_layer_token_embd=CPU && run patch-e2b
serve $L/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-UD-Q4_K_XL.gguf && run patch-0.8b
sudo systemctl stop fp-bench
echo "done rc=$?"

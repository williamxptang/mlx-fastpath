#!/bin/bash
# Plan 4: Qwen4-35B-A3B prompt cache with Patch A2 (checkpoints on natural batch starts): stock build/ vs build-fp/
# at --checkpoint-every 2048 and 1024, all with SRV (default "-b 2048 -ub 512"). Same flags as qwen4-server on :8081 plus -lv 4.
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
serve() {  # build-dir [extra args]
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/$1/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 --moe-cache-mib 1300 -lv 4 "${@:2}"
  for i in $(seq 1 600); do curl -sf localhost:8081/health >/dev/null && { echo "$1 up after ${i}s"; return 0; }; sleep 1; done; return 1
}
run() {  # tag
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/$1.jsonl --tag $1 --rounds 6 --unit fp-bench \
    --corpus "corpus/**/*.md" --nar-calls nar-calls
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed "s/^/$1 vram /"
}
T=${TAG:-q4-a2}; SRV=${SRV:--b 2048 -ub 512}
serve build $SRV && run $T-base
serve build-fp $SRV --checkpoint-junction-min 512 --checkpoint-every 2048 && run $T-e2048
serve build-fp $SRV --checkpoint-junction-min 512 --checkpoint-every 1024 && run $T-e1024
sudo systemctl stop fp-bench
echo "done"

#!/bin/bash
# Plan 4: is Qwen4 prompt time driven by SSD reads? Stock build/ and A2 build-fp/ (every 2048) at -b 2048 -ub 1024,
# with the MB read from the model's disk (sda, /proc/diskstats) and the server's major faults per call (client --disk).
# The GGUF is 36 GB, fp-bench's MemoryMax 27.9 GB (page cache included). -> runs/q4-io-{base,e2048}.jsonl
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
serve() {  # build-dir [extra args]
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/$1/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 --moe-cache-mib 1300 -lv 4 \
    -b 2048 -ub 1024 "${@:2}"
  for i in $(seq 1 600); do curl -sf localhost:8081/health >/dev/null && return 0; sleep 1; done; return 1
}
run() {  # tag
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/$1.jsonl --tag $1 --rounds 6 --unit fp-bench --disk sda \
    --scen new4k sys agent nar-replay --corpus "corpus/**/*.md" --nar-calls nar-calls
}
serve build && run q4-io-base
serve build-fp --checkpoint-junction-min 512 --checkpoint-every 2048 && run q4-io-e2048
sudo systemctl stop fp-bench
echo done

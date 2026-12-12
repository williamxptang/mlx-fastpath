#!/bin/bash
# Plan 4 B3: n-gram drafting on Qwen4 for agent / coding output (copy-heavy edits), on the live qwen4-server setup
# (A2 build-fp, -b 2048 -ub 1024, --cache-ram 2048, every 2048, q8_0 KV, --moe-cache-mib 2700). n-gram drafts cost no
# VRAM; the verify batch runs the CPU experts. decode.py chat / code / edit, 3 runs, 512 tokens greedy.
# -> runs/q4-ng-<tag>-dec.jsonl, runs/q4-ng.result
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
R=runs/q4-ng.result; gio trash -f $R
serve() {  # tag, extra args
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 -b 2048 -ub 1024 --cache-ram 2048 \
    --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --moe-cache-mib 2700 "${@:2}"
  for i in $(seq 1 600); do
    curl -sf localhost:8081/health >/dev/null && { echo "$1: up" | tee -a $R; return 0; }
    systemctl is-active -q fp-bench || break; sleep 1
  done
  echo "$1: DID NOT START" | tee -a $R; journalctl -u fp-bench -n 5 --no-pager -o cat >> $R; return 1
}
measure() {  # tag
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/q4-ng-$1-dec.jsonl --tag $1 --scen chat code edit --runs 3
}
serve none --spec-type none && measure none
serve mod --spec-type ngram-mod && measure mod
serve simple --spec-type ngram-simple && measure simple
serve mapk --spec-type ngram-map-k && measure mapk
serve simple16 --spec-type ngram-simple --spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 16 && measure simple16
sudo systemctl stop fp-bench
echo done | tee -a $R

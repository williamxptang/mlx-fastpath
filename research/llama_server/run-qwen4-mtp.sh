#!/bin/bash
# Plan 4 B1: Qwen4-35B-A3B decode with llama-server's MTP drafting (stock build/): --spec-type none vs draft-mtp at
# --spec-draft-n-max 1 / 2 / 3; decode.py chat / code / edit / narrate, 3 runs each. Greedy drafting is lossless, so
# every setting must give the answer fingerprints of `none`. TAG, NS: see below. EXTRA = server args from the -ub sweep (e.g. "-b 2048 -ub 1024
# --moe-cache-mib 1300"). -> runs/q4-mtp-*.jsonl, runs/q4-mtp.result
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
R=runs/q4-mtp.result; EXTRA=${EXTRA:---moe-cache-mib 1300}
serve() {  # [extra args]
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/build/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 $EXTRA "$@"
  for i in $(seq 1 600); do
    curl -sf localhost:8081/health >/dev/null && { echo "$*: up after ${i}s" | tee -a $R; return 0; }
    systemctl is-active -q fp-bench || break; sleep 1
  done
  echo "$*: DID NOT START" | tee -a $R; journalctl -u fp-bench -n 5 --no-pager -o cat >> $R; return 1
}
measure() {  # tag
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/$1.jsonl --tag $1 --runs 3 --nar-calls nar-calls
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed "s/^/$1 vram /" | tee -a $R
}
: >> $R
T=${TAG:-q4-mtp}   # tag prefix; NS = draft depths ("" = none only)
serve --spec-type none && measure $T-none
for n in ${NS-1 2 3}; do serve --spec-type draft-mtp --spec-draft-n-max $n && measure $T-n$n; done
sudo systemctl stop fp-bench
echo done | tee -a $R

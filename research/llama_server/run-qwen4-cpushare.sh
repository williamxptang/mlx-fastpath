#!/bin/bash
# Plan 4: Qwen4 decode with part of the MoE cache misses computed on the CPU (--moe-cache-cpu-share F) instead of
# uploading every missed expert over PCIe, and the CPU thread count. Live setup otherwise (q8_0 KV, MoE cache
# 2700 MiB, ngram-map-k). decode.py chat / code / edit, 3 runs; the PCIe link gen sampled during decode; the
# MoE cache's own counters from the journal at each stop. -> runs/q4-cs-<tag>-dec.jsonl, runs/q4-cs.result
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
R=runs/q4-cs.result; [ "${APPEND:-}" ] || gio trash -f $R
stop() {
  if systemctl is-active -q fp-bench; then
    c=$(journalctl -u fp-bench -n 0 --show-cursor --no-pager | sed -n "s/-- cursor: //p")
    sudo systemctl stop fp-bench; sleep 2
    journalctl -u fp-bench --after-cursor "$c" --no-pager -o cat | grep -E "llama_moe_cache" | sed "s/^/  /" >> $R
  fi
  sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 2
}
serve() {  # tag threads share
  stop
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t $2 -b 2048 -ub 1024 --cache-ram 2048 \
    --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --spec-type ngram-map-k \
    --moe-cache-mib 2700 --moe-cache-cpu-share $3
  for i in $(seq 1 600); do
    curl -sf localhost:8081/health >/dev/null && { echo "$1 (-t $2, share $3): up" | tee -a $R; return 0; }
    systemctl is-active -q fp-bench || break; sleep 1
  done
  echo "$1: DID NOT START" | tee -a $R; return 1
}
measure() {  # tag
  ( sleep 20; echo "  pcie during decode: $(nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,utilization.gpu --format=csv,noheader)" >> $R ) &
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/q4-cs-$1-dec.jsonl --tag $1 --scen chat code edit --runs 3
  wait
}
CFGS=${CFGS:-"t12s0:12:0 t12s25:12:0.25 t12s50:12:0.5 t12s75:12:0.75 t16s25:16:0.25 t16s50:16:0.5 t8s50:8:0.5"}
for cfg in $CFGS; do
  IFS=: read tag t s <<< "$cfg"
  serve $tag $t $s && measure $tag
done
stop
echo done | tee -a $R

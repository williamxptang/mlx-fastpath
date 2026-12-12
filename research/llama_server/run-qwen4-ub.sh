#!/bin/bash
# Plan 4 (prompt batches): Qwen4-35B-A3B prefill vs ubatch size on the stock build/. With --cpu-moe every prompt
# ubatch costs ~0.65 s whatever its size (A6), so fewer, larger ubatches may prefill faster, VRAM permitting.
# Per -ub: new4k + sys prompt times (client.py, 3 rounds), chat decode (decode.py, 1 run), VRAM after the runs.
# A size that does not start is retried with a smaller --moe-cache-mib. -> runs/q4-ub*.jsonl, runs/q4-ub.result
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
R=runs/q4-ub.result
serve() {  # build-dir [extra args]; same flags as qwen4-server on :8081, the MoE cache size last so it can be overridden
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/$1/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 "${@:2}"
  for i in $(seq 1 600); do
    curl -sf localhost:8081/health >/dev/null && { echo "$1 ${*:2}: up after ${i}s" | tee -a $R; return 0; }
    systemctl is-active -q fp-bench || break; sleep 1
  done
  echo "$1 ${*:2}: DID NOT START" | tee -a $R; journalctl -u fp-bench -n 5 --no-pager -o cat >> $R; return 1
}
measure() {  # tag
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/$1.jsonl --tag $1 --scen new4k sys --rounds ${ROUNDS:-3} \
    --unit fp-bench --corpus "corpus/**/*.md" --nar-calls nar-calls
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/$1-dec.jsonl --tag $1 --scen chat --runs 1 --nar-calls nar-calls
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed "s/^/$1 vram /" | tee -a $R
}
gio trash -f $R
# UBS (ubatch sizes) and MCS (--moe-cache-mib, largest first: a size that fails to start or crashes on a prompt is retried with the next); ROUNDS, SUFFIX for the tags
for ub in ${UBS:-512 1024 2048}; do
  b=$(( ub > 2048 ? ub : 2048 ))
  for mc in ${MCS:-1300 900 500}; do
    serve build -b $b -ub $ub --moe-cache-mib $mc && { measure q4-ub$ub-mc$mc${SUFFIX:-}; curl -sf localhost:8081/health >/dev/null && break; }
  done
done
sudo systemctl stop fp-bench
echo done | tee -a $R

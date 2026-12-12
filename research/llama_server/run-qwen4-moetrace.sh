#!/bin/bash
# Plan 4: which layers' experts the MoE cache holds, on agent / coding work (not NAR). The live qwen4-server setup
# (Q4, MoE cache 2700) on :8081 with LLAMA_MOE_CACHE_TRACE: every expert lookup (layer, the 8 experts of each token).
# Workload: decode.py chat code edit (3 runs), HumanEval every 4th problem (41, greedy), client.py agent agent-replay
# new4k (2 rounds). The trace byte offset after each phase goes to the result file. qwen4-server is stopped for the run
# (VRAM) and started again on its own unit file afterwards.
# -> runs/moe-trace.bin, runs/moe-trace.result; analysis: moe_trace.py
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
T=~/fp-bench/runs/moe-trace.bin; R=runs/moe-trace.result; gio trash -f $R; gio trash -f $T
mark() { echo "phase $1 ends at byte $(stat -c %s $T)" | tee -a $R; }
sudo systemctl stop qwen4-server; sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
  -E LLAMA_MOE_CACHE_TRACE=$T \
  /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
  -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 -b 2048 -ub 1024 --cache-ram 2048 \
  --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --spec-type ngram-map-k \
  --moe-cache-cpu-share 0.9 --moe-cache-mib 2700
for i in $(seq 1 600); do curl -sf localhost:8081/health >/dev/null && break; systemctl is-active -q fp-bench || { echo "DID NOT START" | tee -a $R; exit 1; }; sleep 1; done
mark load
python3 -I decode.py --url http://127.0.0.1:8081 --out runs/mt-dec.jsonl --tag mt --scen chat code edit --runs 3
mark decode
gio trash -f runs/mt-he.jsonl
python3 -I he.py gen --url http://127.0.0.1:8081 --problems humaneval-data/HumanEval.jsonl.gz --out runs/mt-he.jsonl --tag mt --every 4
mark humaneval
python3 -I client.py --url http://127.0.0.1:8081 --out runs/mt-agent.jsonl --tag mt --scen agent agent-replay new4k --rounds 2 \
  --corpus "corpus/**/*.md" --nar-calls nar-calls
mark agent
sudo systemctl stop fp-bench; sleep 2
journalctl -u fp-bench --since "-2h" --no-pager -o cat | grep -E "llama_moe_cache:|MoE cache size" | tail -4 | tee -a $R
sudo systemctl reset-failed qwen4-server 2>/dev/null
sudo systemd-run --unit qwen4-server --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
  /opt/llama/serve-fp.sh "$M" --moe-cache-mib 2700
for i in $(seq 1 600); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
echo "qwen4-server: $(curl -s localhost:8080/health)" | tee -a $R
echo done | tee -a $R

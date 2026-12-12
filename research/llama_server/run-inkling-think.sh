#!/bin/bash
# Plan 4: Inkling-2-Mini part 2. Its chat template ignores enable_thinking and reads reasoning_effort (default 0.9);
# even at "none" (level 0) it reasons before answering (~600-1200 tokens on a HumanEval problem). So:
#   decode.py chat / code / edit (3 runs) with reasoning_effort "none";
#   HumanEval every 4th problem (41, a subset of run-qwen4-q3q4-3r.sh round 1's 82), seed 1, temperature 0.7,
#   reasoning_effort "none", 4096 tokens (answer after the reasoning), tested in the locked-down unit.
# Server as run-inkling-base.sh (MoE cache 2300 MiB, --no-op-offload) with an MoE cache trace.
# -> runs/ink2-dec.jsonl, runs/ink2-he.jsonl, -verdicts.jsonl, runs/ink2-moe-trace.bin, runs/ink2.result
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Inkling-2-Mini/UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf"
Q4="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
HE=~/fp-bench/humaneval-data/HumanEval.jsonl.gz
T=~/fp-bench/runs/ink2-moe-trace.bin; KW='{"enable_thinking": false, "reasoning_effort": "none"}'
R=runs/ink2.result; gio trash -f $R; gio trash -f $T runs/ink2-he.jsonl
sudo systemctl stop qwen4-server 2>/dev/null; sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
  -E LLAMA_MOE_CACHE_TRACE=$T \
  /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
  -fa on --load-mode mmap --lazy-mode on --jinja -t 12 -b 2048 -ub 1024 --cache-ram 2048 --no-op-offload \
  --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --spec-type ngram-map-k \
  --moe-cache-cpu-share 0.9 --moe-cache-mib 2300 -lv 4
for i in $(seq 1 600); do curl -sf localhost:8081/health >/dev/null && break; systemctl is-active -q fp-bench || { echo "DID NOT START" | tee -a $R; exit 1; }; sleep 1; done
python3 -I decode.py --url http://127.0.0.1:8081 --out runs/ink2-dec.jsonl --tag ink2 --scen chat code edit --runs 3 --kwargs "$KW"
echo "decode ends at trace byte $(stat -c %s $T)" | tee -a $R
python3 -I he.py gen --url http://127.0.0.1:8081 --problems $HE --out runs/ink2-he.jsonl --tag ink2-he --every 4 \
  --temperature 0.7 --seed 1 --max-tokens 4096 --kwargs "$KW"
journalctl -u fp-bench --since "-3h" --no-pager -o cat | grep -E "llama_moe_cache:|MoE cache size" | tail -2 | tee -a $R
sudo systemctl stop fp-bench
sudo systemd-run --wait --quiet --unit fp-he-check --uid "$USER" --gid "$USER" -p PrivateNetwork=yes -p PrivateTmp=yes \
  -p ProtectSystem=strict -p ProtectHome=read-only -p ReadWritePaths=~/fp-bench/runs -p NoNewPrivileges=yes \
  -p MemoryMax=8G -p MemorySwapMax=0 -p RuntimeMaxSec=2400 -p WorkingDirectory=~/fp-bench \
  /usr/bin/python3 -I he.py check --problems $HE --gen runs/ink2-he.jsonl --out runs/ink2-he-verdicts.jsonl --timeout 6
echo "ink2-he: $(grep -c '"pass"' runs/ink2-he-verdicts.jsonl) / $(wc -l < runs/ink2-he-verdicts.jsonl) pass" | tee -a $R
sudo systemctl reset-failed qwen4-server 2>/dev/null
sudo systemd-run --unit qwen4-server --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
  /opt/llama/serve-fp.sh "$Q4" --moe-cache-mib 2700
for i in $(seq 1 600); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
echo "qwen4-server: $(curl -s localhost:8080/health)" | tee -a $R
echo done | tee -a $R

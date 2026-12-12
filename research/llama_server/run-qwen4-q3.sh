#!/bin/bash
# Plan 4: Qwen4 UD-Q3_K_XL vs UD-Q4_K_XL on the live setup (serve-fp.sh flags; MoE cache as large as fits:
# Q3's compute buffer is 823 MiB vs Q4's 537, so 2700 MiB does not start).
# Q3: HumanEval (82 problems, sandboxed tests), decode.py chat/code/edit (3 runs), client.py new4k doc16k agent
# agent-replay (5 rounds, SSD reads). Q4 numbers come from he-now / q4-cs-t12s90 / q4-kv-q8_0-mc2700.
# KL vs Q4's f16-KV logits (kl-base-f16.bin): Q3 with f16 KV (the quant alone) and with q8_0 KV (as deployed).
# -> runs/q3-*.jsonl, runs/q3.result, runs/q3-ppl-*.log
set -u; cd ~/fp-bench
M3="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
P=~/fp-bench/humaneval-data/HumanEval.jsonl.gz; KL="<pc>/EVO/AI Staging/fp-bench-test-models/kl-base-f16.bin"
R=runs/q3.result; [ "${APPEND:-}" ] || gio trash -f $R
COMMON=(-ngl 99 --cpu-moe -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -t 12 -b 2048 -ub 1024)
serve() {
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M3" --host 0.0.0.0 --port 8081 "${COMMON[@]}" -c 131072 -np 2 \
    --jinja -lv 4 --cache-ram 2048 --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 \
    --spec-type ngram-map-k --moe-cache-cpu-share 0.9 --moe-cache-mib $1
  for i in $(seq 1 600); do curl -sf localhost:8081/health >/dev/null && { echo "q3 mc$1: up, vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a $R; return 0; }
    systemctl is-active -q fp-bench || break; sleep 1; done
  echo "q3 mc$1: DID NOT START" | tee -a $R; return 1
}
ppl() {  # tag kv
  sudo systemd-run --unit fp-ppl --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 --wait --quiet \
    -p StandardOutput=append:~/fp-bench/runs/q3-ppl-$1.log -p StandardError=inherit \
    /opt/llama/llama.cpp/build-fp/bin/llama-perplexity -m "$M3" "${COMMON[@]}" --moe-cache-mib 1300 -c 16384 --chunks 1 \
    -f ~/fp-bench/ppl-code.txt -ctk $2 -ctv $2 --kl-divergence-base "$KL" --kl-divergence > /dev/null
  echo "ppl $1: $(grep -aE "Mean PPL\(Q\)/|Mean    KLD|99.0%   KLD|RMS Δp|Same top" runs/q3-ppl-$1.log | tr -s ' ' | paste -sd'|')" | tee -a $R
}
serve_any() { for mc in ${MCS:-2700 2400 2100}; do serve $mc && return 0; done; return 1; }
if serve_any; then
  gio trash -f runs/he-q3.jsonl
  python3 -I he.py gen --url http://127.0.0.1:8081 --problems $P --out runs/he-q3.jsonl --tag q3 --every 2
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/q3-dec.jsonl --tag q3 --scen chat code edit --runs 3
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/q3-prompt.jsonl --tag q3 --scen new4k doc16k agent agent-replay \
    --rounds 5 --unit fp-bench --disk sda --corpus "corpus/**/*.md" --nar-calls nar-calls
  echo "q3 rss $(ps -o rss= -p $(systemctl show -p MainPID --value fp-bench)) KB" | tee -a $R
  sudo systemctl stop fp-bench
  sudo systemd-run --wait --quiet --unit fp-he-check --uid "$USER" --gid "$USER" -p PrivateNetwork=yes -p PrivateTmp=yes \
    -p ProtectSystem=strict -p ProtectHome=read-only -p ReadWritePaths=~/fp-bench/runs -p NoNewPrivileges=yes \
    -p MemoryMax=4G -p MemorySwapMax=0 -p RuntimeMaxSec=1200 -p WorkingDirectory=~/fp-bench \
    /usr/bin/python3 -I he.py check --problems $P --gen runs/he-q3.jsonl --out runs/he-q3-verdicts.jsonl
  echo "q3 humaneval: $(grep -c '"pass"' runs/he-q3-verdicts.jsonl) / $(wc -l < runs/he-q3-verdicts.jsonl) pass" | tee -a $R
fi
[ "${SKIP_PPL:-}" ] || { ppl f16 f16; ppl q8_0 q8_0; }
echo done | tee -a $R

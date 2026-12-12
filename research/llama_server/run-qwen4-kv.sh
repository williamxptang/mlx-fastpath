#!/bin/bash
# Plan 4: KV cache compression for Qwen4 on PC-02 (agent / coding workloads, not NAR). The live qwen4-server setup
# (A2 build-fp, -b 2048 -ub 1024, --cache-ram 2048, checkpoints every 2048) with the KV cache as f16 / q8_0 /
# f8_e4m3 / q4_0; the VRAM a smaller KV cache frees goes to the MoE cache, the largest that survives a 16k prompt.
# Speed: client.py new4k doc16k agent agent-replay (5 rounds, SSD reads) + decode.py chat code edit (3 runs).
# Accuracy: llama-perplexity KL divergence vs f16 KV on 16k tokens of C++ source (8k scored, positions 8k-16k).
# -> runs/q4-kv-<type>.jsonl, -dec.jsonl, runs/q4-kv.result, runs/q4-kv-ppl-<type>.log
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
B=/opt/llama/llama.cpp/build-fp/bin
KL="<pc>/EVO/AI Staging/fp-bench-test-models/kl-base-f16.bin"   # ~4 GB, on the EVO
R=runs/q4-kv.result; [ "${PPL_ONLY:-}" ] || gio trash -f $R   # PPL_ONLY=1: accuracy only, results appended
COMMON=(-ngl 99 --cpu-moe -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -t 12 -b 2048 -ub 1024)
stop() { sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3; }
serve() {  # kv-type moe-cache-MiB
  stop
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    $B/llama-server -m "$M" --host 0.0.0.0 --port 8081 "${COMMON[@]}" -c 131072 -np 2 --jinja -lv 4 \
    --cache-ram 2048 --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk $1 -ctv $1 --moe-cache-mib $2
  for i in $(seq 1 600); do
    curl -sf localhost:8081/health >/dev/null && break
    systemctl is-active -q fp-bench || { echo "$1 mc$2: DID NOT START" | tee -a $R; return 1; }; sleep 1
  done
  # probe: one 16k-token prompt; CUDA buffers for long prompts are allocated on first use
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/q4-kv-probe.jsonl --tag probe-$1-$2 --scen doc16k --rounds 1 \
    --corpus "corpus/**/*.md" --nar-calls nar-calls > /dev/null 2>&1
  sleep 2; curl -sf localhost:8081/health >/dev/null || { echo "$1 mc$2: CRASHED ON A 16K PROMPT" | tee -a $R; return 1; }
  echo "$1 mc$2: up, vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a $R
}
measure() {  # tag
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/$1.jsonl --tag $1 --scen new4k doc16k agent agent-replay \
    --rounds 5 --unit fp-bench --disk sda --corpus "corpus/**/*.md" --nar-calls nar-calls
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/$1-dec.jsonl --tag $1 --scen chat code edit --runs 3
  echo "$1 vram after $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a $R
}
ppl() {  # kv-type [extra]
  sudo systemd-run --unit fp-ppl --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 --wait \
    -p StandardOutput=append:~/fp-bench/runs/q4-kv-ppl-$1.log -p StandardError=inherit \
    $B/llama-perplexity -m "$M" "${COMMON[@]}" --moe-cache-mib 1300 -c 16384 --chunks 1 -f ~/fp-bench/ppl-code.txt \
    -ctk $1 -ctv $1 "${@:2}" > /dev/null
  echo "ppl $1: $(grep -E "Final estimate|Mean    KLD|Same top|RMS Δp|Mean PPL\(Q\)" runs/q4-kv-ppl-$1.log | tr -s ' ' | paste -sd'|')" | tee -a $R
}
# speed: each type with the largest MoE cache that fits
[ "${PPL_ONLY:-}" ] || for spec in "f16:1300" "q8_0:3000 2700 2400 2100 1800" "f8_e4m3:3000 2700 2400 2100 1800" "q4_0:3800 3400 3000 2600 2200"; do
  t=${spec%%:*}
  for mc in ${spec#*:}; do serve $t $mc && { measure q4-kv-$t-mc$mc; break; }; done
done
stop
# accuracy (GPU free): f16 writes the base logits, the others compare against it
ppl f16 --kl-divergence-base "$KL"
# (f8_e4m3 is left out: "FP8 cache is not supported for architecture 'qwen4exp'")
for t in q8_0 q4_0; do ppl $t --kl-divergence-base "$KL" --kl-divergence; done
echo done | tee -a $R

#!/bin/bash
# Plan 4: Inkling-2-Mini (UD-Q4_K_XL, inkling2_loop: 24 layers, 6-17 run 3 passes = 48) on PC-02, agent / coding use
# (not NAR), against the live Qwen4 setup. Same flags as serve-fp.sh except:
#   --no-op-offload: with op offload the scheduler reserves 7.8 GB of GPU compute buffer (CPU experts copied to the GPU
#     for big batches), 1.2 GB without it; big prompt batches then run their experts on the CPU.
#   MoE cache: the largest of the sizes below that starts, decodes and survives a 16k-token prompt.
# Speed: client.py new4k doc16k agent agent-replay (5 rounds) + decode.py chat code edit (3 runs).
# Quality: as run-qwen4-q3q4-3r.sh rounds 1 and 2 (fresh server each): HumanEval 82 (every second), seed 1, 768 tokens;
#   LiveCodeBench test6 part a (40 hard + 10 medium), seed 2, 2048 tokens; temperature 0.7, top-p 0.8, top-k 20,
#   thinking off. The LiveCodeBench run writes an MoE cache trace (LLAMA_MOE_CACHE_TRACE). Generated code is tested in
#   a locked-down unit. qwen4-server is stopped for the run and started again on its unit file afterwards.
# -> runs/ink-*.jsonl, runs/ink-moe-trace.bin, runs/ink.result
# Ran 2026-12-08 up to the decode runs only: Inkling ignores enable_thinking and reasoned through every code answer,
# so the run was stopped and the decode and quality part was redone at reasoning_effort "none" (run-inkling-think.sh).
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Inkling-2-Mini/UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf"
Q4="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
HE=~/fp-bench/humaneval-data/HumanEval.jsonl.gz; LCB=~/fp-bench/eval-data/livecodebench/test6.jsonl
T=~/fp-bench/runs/ink-moe-trace.bin
R=runs/ink.result; gio trash -f $R
stop() { sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3; }
serve() {  # moe-cache-MiB [extra systemd-run args]
  stop
  sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 "${@:2}" \
    /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on --jinja -t 12 -b 2048 -ub 1024 --cache-ram 2048 --no-op-offload \
    --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --spec-type ngram-map-k \
    --moe-cache-cpu-share 0.9 --moe-cache-mib $1 -lv 4
  for i in $(seq 1 600); do
    curl -sf localhost:8081/health >/dev/null && return 0
    systemctl is-active -q fp-bench || { echo "mc$1: DID NOT START" | tee -a $R; return 1; }; sleep 1
  done
  echo "mc$1: NOT HEALTHY" | tee -a $R; return 1
}
probe() {  # moe-cache-MiB: one decode (CUDA graphs are built on first use) and one 16k-token prompt
  serve $1 || return 1
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/ink-probe-dec.jsonl --tag probe-$1 --scen code --runs 1 >/dev/null 2>&1
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/ink-probe.jsonl --tag probe-$1 --scen doc16k --rounds 1 \
    --corpus "corpus/**/*.md" --nar-calls nar-calls >/dev/null 2>&1
  sleep 2; curl -sf localhost:8081/health >/dev/null || { echo "mc$1: CRASHED IN THE PROBE" | tee -a $R; return 1; }
  echo "mc$1: up, vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a $R
}
stats() { journalctl -u fp-bench --since "-3h" --no-pager -o cat | grep -E "llama_moe_cache:|MoE cache size" | tail -2 | sed "s/^/$1 /" | tee -a $R; }
quality() {  # tag set problems seed max-tokens extra...
  python3 -I he.py gen --url http://127.0.0.1:8081 --problems $3 --out runs/$1.jsonl --tag $1 --set $2 \
    --temperature 0.7 --seed $4 --max-tokens $5 "${@:6}"
  stats $1; stop
  sudo systemd-run --wait --quiet --unit fp-he-check --uid "$USER" --gid "$USER" -p PrivateNetwork=yes -p PrivateTmp=yes \
    -p ProtectSystem=strict -p ProtectHome=read-only -p ReadWritePaths=~/fp-bench/runs -p NoNewPrivileges=yes \
    -p MemoryMax=8G -p MemorySwapMax=0 -p RuntimeMaxSec=2400 -p WorkingDirectory=~/fp-bench \
    /usr/bin/python3 -I he.py check --set $2 --problems $3 --gen runs/$1.jsonl --out runs/$1-verdicts.jsonl --timeout 6
  echo "$1: $(grep -c '"pass"' runs/$1-verdicts.jsonl) / $(wc -l < runs/$1-verdicts.jsonl) pass" | tee -a $R
}

sudo systemctl stop qwen4-server
MC=; for mc in 2300 2000 1700 1400 1100; do probe $mc && { MC=$mc; break; }; done
if [ -n "$MC" ]; then
  echo "MoE cache $MC MiB" | tee -a $R
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/ink-speed.jsonl --tag ink --scen new4k doc16k agent agent-replay \
    --rounds 5 --unit fp-bench --disk sda --corpus "corpus/**/*.md" --nar-calls nar-calls
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/ink-dec.jsonl --tag ink --scen chat code edit --runs 3
  stats speed
  gio trash -f runs/ink-he.jsonl runs/ink-lcb.jsonl $T
  serve $MC && quality ink-he humaneval $HE 1 768 --every 2
  serve $MC -E LLAMA_MOE_CACHE_TRACE=$T && quality ink-lcb lcb $LCB 2 2048 --part a
fi
stop
sudo systemctl reset-failed qwen4-server 2>/dev/null
sudo systemd-run --unit qwen4-server --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
  /opt/llama/serve-fp.sh "$Q4" --moe-cache-mib 2700
for i in $(seq 1 600); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
echo "qwen4-server: $(curl -s localhost:8080/health)" | tee -a $R
echo done | tee -a $R

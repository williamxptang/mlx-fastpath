#!/bin/bash
# Plan 4: Qwen4 Q4 vs Q3 on the live setup, 3 rounds, each on its own eval set, sampled (temperature 0.7, top-p 0.8,
# top-k 20, thinking off; the same seed for both models within a round). Every run starts a fresh server (empty KV,
# prompt cache, checkpoints and MoE cache); the model order alternates per round. Generated code is tested in a
# locked-down unit (no network, read-only system and home except runs/).
#   round 1: HumanEval, 82 of 164 (every second), seed 1, 768 tokens
#   round 2: LiveCodeBench release_v6 test6 (Jan-Apr 2025), part a: 40 hard + 10 medium, seed 2, 2048 tokens
#   round 3: the same, part b (disjoint), seed 3
# -> runs/ab3-<round>-<model>.jsonl, -verdicts.jsonl, runs/ab3.result
set -u; cd ~/fp-bench
HE=~/fp-bench/humaneval-data/HumanEval.jsonl.gz; LCB=~/fp-bench/eval-data/livecodebench/test6.jsonl
Q4="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
Q3="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
R=runs/ab3.result; gio trash -f $R
serve() {  # model-path moe-cache-MiB
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$1" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 -b 2048 -ub 1024 --cache-ram 2048 \
    --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --spec-type ngram-map-k \
    --moe-cache-cpu-share 0.9 --moe-cache-mib $2
  for i in $(seq 1 600); do curl -sf localhost:8081/health >/dev/null && return 0; systemctl is-active -q fp-bench || break; sleep 1; done
  echo "server for $1 DID NOT START" | tee -a $R; return 1
}
one() {  # round model set problems seed max-tokens [part]
  local tag=ab3-$1-$2 path mc
  [ $2 = q4 ] && { path=$Q4; mc=2700; } || { path=$Q3; mc=2400; }
  serve "$path" $mc || return
  gio trash -f runs/$tag.jsonl
  local extra=(); [ $3 = lcb ] && extra=(--part $7) || extra=(--every 2)
  python3 -I he.py gen --url http://127.0.0.1:8081 --problems $4 --out runs/$tag.jsonl --tag $tag --set $3 \
    --temperature 0.7 --seed $5 --max-tokens $6 "${extra[@]}"
  sudo systemctl stop fp-bench
  sudo systemd-run --wait --quiet --unit fp-he-check --uid "$USER" --gid "$USER" -p PrivateNetwork=yes -p PrivateTmp=yes \
    -p ProtectSystem=strict -p ProtectHome=read-only -p ReadWritePaths=~/fp-bench/runs -p NoNewPrivileges=yes \
    -p MemoryMax=8G -p MemorySwapMax=0 -p RuntimeMaxSec=2400 -p WorkingDirectory=~/fp-bench \
    /usr/bin/python3 -I he.py check --set $3 --problems $4 --gen runs/$tag.jsonl --out runs/$tag-verdicts.jsonl --timeout 6
  echo "$tag: $(grep -c '"pass"' runs/$tag-verdicts.jsonl) / $(wc -l < runs/$tag-verdicts.jsonl) pass" | tee -a $R
}
one r1 q4 humaneval $HE 1 768;  one r1 q3 humaneval $HE 1 768
one r2 q3 lcb $LCB 2 2048 a;    one r2 q4 lcb $LCB 2 2048 a
one r3 q4 lcb $LCB 3 2048 b;    one r3 q3 lcb $LCB 3 2048 b
echo done | tee -a $R

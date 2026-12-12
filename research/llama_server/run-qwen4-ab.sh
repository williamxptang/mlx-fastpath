#!/bin/bash
# Plan 4: this morning's qwen4-server vs now, on HumanEval (82 of 164 problems, greedy, thinking off): pass rate,
# decode tok/s, prompt time and seconds per problem. Generated code is tested in a locked-down unit (no network,
# read-only system and home except runs/). -> runs/he-{morning,now}.jsonl, -verdicts.jsonl, runs/he-ab.result
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
P=~/fp-bench/humaneval-data/HumanEval.jsonl.gz; R=runs/he-ab.result; gio trash -f $R
BASE=(-m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 -fa on --load-mode mmap --lazy-mode on
      -ot per_layer_token_embd=CPU --jinja -t 12)
MORNING=(/opt/llama/llama.cpp/build/bin/llama-server "${BASE[@]}" --moe-cache-mib 1300)
NOW=(/opt/llama/llama.cpp/build-fp/bin/llama-server "${BASE[@]}" -b 2048 -ub 1024 --cache-ram 2048
     --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --spec-type ngram-map-k
     --moe-cache-cpu-share 0.9 --moe-cache-mib 2700)
serve() {  # tag argv...
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
  sudo systemd-run --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 "${@:2}"
  for i in $(seq 1 600); do curl -sf localhost:8081/health >/dev/null && { echo "$1: up" | tee -a $R; return 0; }
    systemctl is-active -q fp-bench || break; sleep 1; done
  echo "$1: DID NOT START" | tee -a $R; return 1
}
run() {  # tag
  gio trash -f runs/he-$1.jsonl
  python3 -I he.py gen --url http://127.0.0.1:8081 --problems $P --out runs/he-$1.jsonl --tag $1 --every 2
  sudo systemd-run --wait --quiet --unit fp-he-check --uid "$USER" --gid "$USER" -p PrivateNetwork=yes -p PrivateTmp=yes \
    -p ProtectSystem=strict -p ProtectHome=read-only -p ReadWritePaths=~/fp-bench/runs -p NoNewPrivileges=yes \
    -p MemoryMax=4G -p MemorySwapMax=0 -p RuntimeMaxSec=1200 -p WorkingDirectory=~/fp-bench \
    /usr/bin/python3 -I he.py check --problems $P --gen runs/he-$1.jsonl --out runs/he-$1-verdicts.jsonl
  echo "$1: $(grep -c '"pass"' runs/he-$1-verdicts.jsonl) / $(wc -l < runs/he-$1-verdicts.jsonl) pass" | tee -a $R
}
serve now "${NOW[@]}" && run now
serve morning "${MORNING[@]}" && run morning
sudo systemctl stop fp-bench
echo done | tee -a $R

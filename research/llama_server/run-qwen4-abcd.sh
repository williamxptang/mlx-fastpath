#!/bin/bash
# Plan 4: quick A/B/C/D eval of qwen4-server's setups, agent / coding use (not NAR), owner 2026-12-08.
#   A = yesterday's beginning (qwen4-server.unit-before-fp.txt): stock build, serve.sh, old file, MoE cache 1300,
#       f16 KV, -ub 512, no drafting.
#   B = last night (qwen4-server.unit-before-mtp.txt): serve-fp.sh flags, old file, MoE cache 2700, run with the fork
#       binary from before today's patches (llama-server.before-ngramfix: Patches A + A2).
#   C = now (deployed): serve-fp-mtp.sh flags, new MTP head file, MoE cache 1500, build-fp (Patches A, A2, B, C).
#   D = candidate: C + one shared 96k KV pool, draft ubatch 256, draft KV q4_0, pinned experts (--load-mode none),
#       MoE cache 2024, with RAM safeguards -ctxcp 8 and --cache-ram 1024.
# Per setup (fresh server, :8081): decode.py chat/code/edit x3; client.py new4k/agent/agent-replay x5; HumanEval every
# 4th (41) and GSM8K every 26th (51), both greedy, thinking off, 768 tokens; toolcall_probe.py OpenCode deletion x6 +
# simple delete x2. Generated code is tested in the locked-down unit. qwen4-server is stopped for the run and started
# again on C afterwards. -> runs/abcd-*.jsonl, runs/abcd.result
set -u; cd ~/fp-bench
OLD="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
NEW="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL-mtp1207/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
HE=~/fp-bench/humaneval-data/HumanEval.jsonl.gz; GSM=~/fp-bench/eval-data/gsm8k/gsm8k-test.jsonl
ls runs/abcd-*.jsonl runs/abcd.result >/dev/null 2>&1 && { echo "runs/abcd-*.jsonl or abcd.result exist: move them to the Trash first"; exit 1; }
R=runs/abcd.result; : > $R
log() { echo "$*" | tee -a $R; }
swap_used() { free -m | awk '/^Swap:/ {print $3}'; }
COMMON=(--host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -np 2 -fa on --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12)
FP=(-b 2048 -ub 1024 --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --moe-cache-cpu-share 0.9)
declare -A BIN MODEL ARGS
BIN[A]=/opt/llama/llama.cpp/build/bin/llama-server; MODEL[A]=$OLD
ARGS[A]="-c 131072 --load-mode mmap --moe-cache-mib 1300"
BIN[B]=/opt/llama/llama-server.before-ngramfix; MODEL[B]=$OLD
ARGS[B]="-c 131072 --load-mode mmap --cache-ram 2048 --spec-type ngram-map-k --moe-cache-mib 2700"
BIN[C]=/opt/llama/llama.cpp/build-fp/bin/llama-server; MODEL[C]=$NEW
ARGS[C]="-c 131072 --load-mode mmap --cache-ram 2048 --spec-type draft-mtp,ngram-map-k -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 2 --moe-cache-mib 1500"
BIN[D]=/opt/llama/llama.cpp/build-fp/bin/llama-server; MODEL[D]=$NEW
ARGS[D]="-kvu -c 98304 --load-mode none --cache-ram 1024 -ctxcp 8 --spec-type draft-mtp,ngram-map-k -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 2 --spec-draft-n-ubatch 256 --moe-cache-mib 2024"
stop() { sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3; }
serve() {  # setup
  local s=$1 extra=(); [ $s != A ] && extra=("${FP[@]}")
  stop
  # shellcheck disable=SC2086
  sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    "${BIN[$s]}" -m "${MODEL[$s]}" "${COMMON[@]}" "${extra[@]}" ${ARGS[$s]}
  log "$s: $(basename "${BIN[$s]}") $(basename "$(dirname "${MODEL[$s]}")") ${COMMON[*]} ${extra[*]} ${ARGS[$s]}"
  for i in $(seq 1 900); do
    curl -sf localhost:8081/health >/dev/null && { log "$s: up, vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), swap used $(swap_used) MiB, $(free -m | awk '/^Mem:/ {print "mem available " $7 " MiB"}')"; return 0; }
    systemctl is-active -q fp-bench || { log "$s: DID NOT START"; return 1; }; sleep 1
  done
  log "$s: NOT HEALTHY"; return 1
}
check() {  # tag
  sudo systemd-run --wait --quiet --unit fp-he-check --uid "$USER" --gid "$USER" -p PrivateNetwork=yes -p PrivateTmp=yes \
    -p ProtectSystem=strict -p ProtectHome=read-only -p ReadWritePaths=~/fp-bench/runs -p NoNewPrivileges=yes \
    -p MemoryMax=8G -p MemorySwapMax=0 -p RuntimeMaxSec=2400 -p WorkingDirectory=~/fp-bench \
    /usr/bin/python3 -I he.py check --problems $HE --gen runs/$1.jsonl --out runs/$1-verdicts.jsonl --timeout 6
}
U=http://127.0.0.1:8081
SWAP0=$(swap_used); log "start $(date '+%F %T'), swap used $SWAP0 MiB"
sudo systemctl stop qwen4-server
for s in A B C D; do
  serve $s || continue
  S0=$(swap_used)
  ( while sleep 5; do [ -f runs/abcd-$s.done ] && exit 0
      [ $(( $(swap_used) - S0 )) -gt 64 ] && { sudo systemctl stop fp-bench; echo "$s: SWAP GREW to $(swap_used) MiB, server stopped" >> $R; exit 0; }
    done ) &
  python3 -I decode.py --url $U --out runs/abcd-dec.jsonl --tag $s --scen chat code edit --runs 3 >/dev/null 2>&1
  python3 -I client.py --url $U --out runs/abcd-pr.jsonl --tag $s --scen new4k agent agent-replay --rounds 5 \
    --unit fp-bench --disk sda --corpus "corpus/**/*.md" --nar-calls nar-calls >/dev/null 2>&1
  python3 -I he.py gen --url $U --problems $HE --out runs/abcd-he-$s.jsonl --tag abcd-he-$s --every 4 \
    --temperature 0 --seed 1 --max-tokens 768 >/dev/null 2>&1
  python3 -I math_eval.py --url $U --problems $GSM --out runs/abcd-math.jsonl --tag $s --every 26 --max-tokens 768 | tee -a $R
  python3 -I toolcall_probe.py --url $U --out runs/abcd-tool.jsonl --tag $s --runs 6 --cases opencode-delete-all >/dev/null 2>&1
  python3 -I toolcall_probe.py --url $U --out runs/abcd-tool.jsonl --tag $s --runs 2 --cases delete >/dev/null 2>&1
  log "$s: swap used $(swap_used) MiB, $(free -m | awk '/^Mem:/ {print "mem available " $7 " MiB"}'), vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  touch runs/abcd-$s.done; wait
  stop; check abcd-he-$s
done
log "swap used at the end $(swap_used) MiB (start $SWAP0)"
sudo systemctl reset-failed qwen4-server 2>/dev/null
sudo systemd-run --unit qwen4-server --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
  /opt/llama/serve-fp-mtp.sh "$NEW" --moe-cache-mib 1500
for i in $(seq 1 600); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
log "qwen4-server: $(curl -s localhost:8080/health)"
python3 -I abcd_summary.py runs | tee -a $R
log "done $(date '+%F %T')"

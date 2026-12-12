#!/bin/bash
# Plan 4: the full quality eval of UD-IQ4_XS (owner 2026-12-09: "Do the full Eval test for the new XS"), agent / coding
# use. Every server is mode fast's exact flag set (<pc>/EVO/llama.cpp/server/qwen4-fast.sh) with only the model file and port changed
# (later flags win), as unit fp-bench on :8081; qwen4-server is stopped for the run and back on fast at the end.
#   1. the A/B/C/D eval (run-qwen4-abcd.sh) on one fresh server: decode.py chat/code/edit x3; client.py new4k/agent/
#      agent-replay x5; HumanEval every 4th (41) and GSM8K every 26th (51), greedy, thinking off, 768 tokens;
#      toolcall_probe.py OpenCode deletion x6 + simple delete x2. Files are named as abcd's with tag D in runs/iqe/, so
#      `abcd_summary.py runs/iqe` gives UD-IQ4_XS's column to set beside UD-Q4_K_XL's D (the same setup).
#   2. the 3 sampled rounds (run-qwen4-q3q4-3r.sh / run-qwen4-mtp1207-abc.sh: temperature 0.7, top-p 0.8, top-k 20,
#      thinking off, a fresh server per round): HumanEval 82 (every 2nd) seed 1 768 tokens; LiveCodeBench test6 part a
#      seed 2 and part b seed 3, 2048 tokens. UD-Q4_K_XL's are runs abc-r*-B (92 / 182).
#   3. KL divergence and perplexity against UD-Q4_K_XL's f16-KV logits (kl-base-f16.bin, 16k tokens of code; the main
#      model of that file equals the served one, only the MTP head differs), KV f16 and q8_0, as run-qwen4-q3.sh.
# Generated code is tested in the locked-down unit. A swap growth over 64 MiB stops the server (as abcd).
# -> runs/iqe/*, runs/iqe.result
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}    # the bench folder (owner 2026-12-09: in AI Staging, not the system drive)
set -u; cd "$B" || exit 1
IQ4="<pc>/Sabrent/AI/LLM/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
HE=humaneval-data/HumanEval.jsonl.gz; GSM=eval-data/gsm8k/gsm8k-test.jsonl    # below $B (the runs and the checks start there)
LCB=eval-data/livecodebench/test6.jsonl
KL="<pc>/Sabrent/AI Staging/fp-bench-test-models/kl-base-f16.bin"
for f in runs/iqe runs/iqe.result; do [ -e $f ] && { echo "$f exists: move it to the Trash first"; exit 1; }; done
mkdir -p runs/iqe; R=runs/iqe.result; : > $R
U=http://127.0.0.1:8081
log() { echo "$*" | tee -a $R; }
swap_used() { free -m | awk '/^Swap:/ {print $3}'; }
mem_avail() { free -m | awk '/^Mem:/ {print $7}'; }
stop() { sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3; }
restore() { stop; log "swap used at the end $(swap_used) MiB (start $SWAP0)"; log "restore: $(<pc>/EVO/llama.cpp/server/qwen4-mode fast | tr '\n' ' ')"; log "done $(date '+%F %T')"; }
serve() {  # label
  stop
  sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    <pc>/EVO/llama.cpp/server/qwen4-fast.sh -m "$IQ4" --port 8081
  for i in $(seq 1 900); do
    curl -sf $U/health >/dev/null && { log "$1: up in $i s, vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), swap used $(swap_used) MiB, mem available $(mem_avail) MiB"; return 0; }
    systemctl is-active -q fp-bench || { log "$1: DID NOT START"; return 1; }; sleep 1
  done
  log "$1: NOT HEALTHY"; return 1
}
watch_swap() {  # done-file; stops the server if swap grows by more than 64 MiB
  local s0; s0=$(swap_used)
  ( while sleep 5; do [ -f "$1" ] && exit 0
      [ $(( $(swap_used) - s0 )) -gt 64 ] && { sudo systemctl stop fp-bench; echo "SWAP GREW to $(swap_used) MiB, server stopped" >> $R; exit 0; }
    done ) &
}
check() {  # tag set problems
  sudo systemd-run --wait --quiet --unit fp-he-check --uid "$USER" --gid "$USER" -p PrivateNetwork=yes -p PrivateTmp=yes \
    -p ProtectSystem=strict -p ProtectHome=read-only -p "ReadWritePaths=\"$B/runs\"" -p NoNewPrivileges=yes \
    -p MemoryMax=8G -p MemorySwapMax=0 -p RuntimeMaxSec=2400 -p "WorkingDirectory=$B" \
    /usr/bin/python3 -I he.py check --set $2 --problems $3 --gen runs/iqe/$1.jsonl --out runs/iqe/$1-verdicts.jsonl --timeout 6
  log "$1: $(grep -c '"pass"' runs/iqe/$1-verdicts.jsonl) / $(wc -l < runs/iqe/$1-verdicts.jsonl) pass"
}
round() {  # tag set seed tokens extra...
  serve $1 || return
  watch_swap runs/iqe/$1.done
  python3 -I he.py gen --url $U --problems $([ $2 = lcb ] && echo $LCB || echo $HE) --out runs/iqe/$1.jsonl --tag $1 \
    --set $2 --temperature 0.7 --seed $3 --max-tokens $4 "${@:5}" >/dev/null 2>&1
  touch runs/iqe/$1.done; wait; stop
  check $1 $2 $([ $2 = lcb ] && echo $LCB || echo $HE)
}
ppl() {  # tag kv
  sudo systemd-run --unit fp-ppl --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 --wait --quiet \
    -p "StandardOutput=append:$B/runs/iqe/ppl-$1.log" -p StandardError=inherit \
    <pc>/EVO/llama.cpp/source/build-fp/bin/llama-perplexity -m "$IQ4" -ngl 99 --cpu-moe -fa on --load-mode mmap --lazy-mode on \
    -ot per_layer_token_embd=CPU -t 12 -b 2048 -ub 1024 --moe-cache-mib 1300 -c 16384 --chunks 1 \
    -f "$B/ppl-code.txt" -ctk $2 -ctv $2 --kl-divergence-base "$KL" --kl-divergence > /dev/null
  log "ppl $1: $(grep -aE "Mean PPL\(Q\)/|Mean    KLD|99.0%   KLD|RMS Δp|Same top" runs/iqe/ppl-$1.log | tr -s ' ' | paste -sd'|')"
}

SWAP0=$(swap_used); log "start $(date '+%F %T'), swap used $SWAP0 MiB, model $IQ4"
sudo systemctl stop qwen4-server
trap restore EXIT

# 1. the A/B/C/D eval
if serve abcd; then
  watch_swap runs/iqe/abcd.done
  python3 -I decode.py --url $U --out runs/iqe/abcd-dec.jsonl --tag D --scen chat code edit --runs 3 >/dev/null 2>&1
  python3 -I client.py --url $U --out runs/iqe/abcd-pr.jsonl --tag D --scen new4k agent agent-replay --rounds 5 \
    --unit fp-bench --disk nvme0n1 --corpus "corpus/**/*.md" --nar-calls nar-calls >/dev/null 2>&1
  python3 -I he.py gen --url $U --problems $HE --out runs/iqe/abcd-he-D.jsonl --tag abcd-he-D --every 4 \
    --temperature 0 --seed 1 --max-tokens 768 >/dev/null 2>&1
  python3 -I math_eval.py --url $U --problems $GSM --out runs/iqe/abcd-math.jsonl --tag D --every 26 --max-tokens 768 | tee -a $R
  python3 -I toolcall_probe.py --url $U --out runs/iqe/abcd-tool.jsonl --tag D --runs 6 --cases opencode-delete-all >/dev/null 2>&1
  python3 -I toolcall_probe.py --url $U --out runs/iqe/abcd-tool.jsonl --tag D --runs 2 --cases delete >/dev/null 2>&1
  log "abcd: swap used $(swap_used) MiB, mem available $(mem_avail) MiB, vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  touch runs/iqe/abcd.done; wait; stop
  check abcd-he-D humaneval $HE
  python3 -I abcd_summary.py runs/iqe | tee -a $R
fi

# 2. the 3 sampled rounds
round iqe-r1 humaneval 1 768 --every 2
round iqe-r2 lcb 2 2048 --part a
round iqe-r3 lcb 3 2048 --part b

# 3. KL and perplexity against UD-Q4_K_XL
stop; ppl f16 f16; ppl q8_0 q8_0

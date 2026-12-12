#!/bin/bash
# Part 2 of run-qwen4-dials.sh (phases 2-6), started after part 1 showed that --n-cpu-moe 40 does not start
# ("failed to create MTP context"; inside the combinations it started but cost ~880 MiB of VRAM): the combinations keep
# --cpu-moe. Part 1's sized servers passed the 60k probe and then ran out of VRAM on the next edit (a 32-token n-gram
# draft needs a new, larger CUDA graph), so the probe here adds an edit after the 60k prompt and sizing tries more
# steps down. Sampled drafting (part 1: no gain) is not repeated. BASEU = part 1's base VRAM.
# Plan 4: the flag-only dials from the 7-dial audit (2026-12-08), agent / coding use (not NAR). One server at a time on
# :8081 (unit fp-bench); qwen4-server is stopped for the run and started again on its deployed config at the end.
# Base = the deployed setup (serve-fp-mtp.sh: new MTP head, depth 2, MoE cache 1500, CPU share 0.9, q8_0 KV), -lv 4
# in every run so the buffer sizes and MoE cache hit rates are logged.
#   0. base: survival probe (decode, a 60k-token prompt, decode), decode chat/code/edit x3, prompts
#      new4k / agent / agent-replay x5 and doc16k x3 (the first prompt times with MTP on).
#   1. VRAM singles at MoE cache 1500 (startup log + one decode each): --n-cpu-moe 40 instead of --cpu-moe;
#      --spec-draft-n-ubatch 512 / 256; draft KV q4_0; one shared KV pool (-kvu) of 65,536 / 98,304 tokens.
#   2. combined VRAM savers (n-cpu-moe 40, draft ubatch 256, draft KV q4_0) with a 64k and a 96k shared pool: the
#      largest MoE cache that survives the 60k probe (candidates from the freed VRAM), then decode and prompts.
#   3. on the 96k combination: CPU share 0.95 / 0.97 (decode).
#   4. pinned experts (--load-mode none; the per-layer embedding table stays lazy-mapped): probe, decode, prompts.
#      Stopped at once if system swap grows by more than 64 MiB.
#   5. sampled requests (HumanEval every 4th, T 0.7, seed 1): greedy vs probabilistic drafting, tok/s and pass.
#   6. threads: GOMP_SPINCOUNT=10000000; --cpu-range(-batch) 0-11 --cpu-strict 1 (one thread per physical core).
# -> runs/dial-*.jsonl, runs/dial.result
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL-mtp1207/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
HE=~/fp-bench/humaneval-data/HumanEval.jsonl.gz
ls runs/dial2.result >/dev/null 2>&1 && { echo "runs/dial2.result exists from an earlier run: move it to the Trash first"; exit 1; }
R=runs/dial2.result; gio trash -f $R
log() { echo "$*" | tee -a $R; }
swap_used() { free -m | awk '/^Swap:/ {print $3}'; }
defaults() {
  PLACE=(--cpu-moe); CTX=(-c 131072); KVU=(); DUB=(); DKV=(-ctkd q8_0 -ctvd q8_0); LM=mmap; SHARE=0.9; ENVS=(); EXTRA=()
}
stop() { sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3; }
srv() {  # tag moe-cache-MiB: start with the current dial variables, wait for health
  stop
  sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    "${ENVS[@]}" /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 \
    "${PLACE[@]}" "${CTX[@]}" "${KVU[@]}" -np 2 -fa on --load-mode $LM --lazy-mode on -ot per_layer_token_embd=CPU \
    --jinja -t 12 -b 2048 -ub 1024 --cache-ram 2048 --checkpoint-junction-min 512 --checkpoint-every 2048 \
    -ctk q8_0 -ctv q8_0 --spec-type draft-mtp,ngram-map-k "${DKV[@]}" --spec-draft-n-max 2 "${DUB[@]}" \
    --moe-cache-cpu-share $SHARE --moe-cache-mib $2 "${EXTRA[@]}" -lv 4
  for i in $(seq 1 900); do
    curl -sf localhost:8081/health >/dev/null && { vram "$1"; return 0; }
    systemctl is-active -q fp-bench || { log "$1 mc$2: DID NOT START"; jr | grep -iE "error|fail|alloc" | tail -3 | tee -a $R; return 1; }
    sleep 1
  done
  log "$1 mc$2: NOT HEALTHY"; return 1
}
jr() { journalctl -u fp-bench _SYSTEMD_INVOCATION_ID=$(systemctl show -p InvocationID --value fp-bench) --no-pager -o cat; }
vram() {
  log "$1: vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), swap used $(swap_used) MiB"
  jr | grep -E "CUDA0 model buffer|CUDA_Host model buffer|CPU_Mapped model buffer size = 2|CUDA0 KV buffer|RS buffer|CUDA0 compute buffer|h_nextn buffer|MoE cache (size|budget)|moe_cache.*(MiB|groups)" \
    | sed "s/^/  $1 /" | tee -a $R
}
hits() { jr | grep -E "llama_moe_cache: ubatch <= 8" | tail -1 | sed "s/^/  $1 /" | tee -a $R; }
alive() { sleep 2; curl -sf localhost:8081/health >/dev/null; }
probe() {  # tag: decode, 60k-token prompt, edit + decode; the server must survive
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/dial-probe.jsonl --tag $1-a --scen code --runs 1 >/dev/null 2>&1
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/dial-probe.jsonl --tag $1 --scen doc60k --rounds 1 \
    --corpus "corpus/**/*.md" --nar-calls nar-calls >/dev/null 2>&1
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/dial-probe.jsonl --tag $1-b --scen edit code --runs 1 >/dev/null 2>&1
  if alive; then
    log "$1: SURVIVED the 60k probe; doc60k $(python3 -I -c "import json,sys; r=[json.loads(l) for l in open('runs/dial-probe.jsonl') if json.loads(l)['tag']==sys.argv[1]]; print(r[-1].get('prompt_n'), 'tokens', r[-1].get('seconds'), 's')" $1), vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    return 0
  fi
  log "$1: CRASHED in the 60k probe"; jr | grep -iE "error|out of memory|fail" | tail -3 | tee -a $R; return 1
}
decode() {  # tag [runs]
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/dial-dec.jsonl --tag $1 --scen chat code edit --runs ${2:-3} >/dev/null 2>&1
  python3 -I - "$1" <<'EOF' | tee -a $R
import json, statistics as st, sys, collections
d = collections.defaultdict(list)
for l in open("runs/dial-dec.jsonl"):
    r = json.loads(l)
    if r["tag"] == sys.argv[1]:
        p, a = r["predicted_n"], r.get("accepted") or 0
        d[r["scen"]].append((r["tok_s"], p / max(p - a, 1)))
m = {k: (round(st.median(t for t, _ in v), 1), round(st.median(s for _, s in v), 2)) for k, v in d.items()}
print(f"decode {sys.argv[1]}: " + "  ".join(f"{k} {t} tok/s ({s} tok/step)" for k, (t, s) in m.items()))
EOF
  hits $1
}
prompts() {  # tag
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/dial-pr.jsonl --tag $1 --scen new4k agent agent-replay \
    --rounds 5 --unit fp-bench --disk sda --corpus "corpus/**/*.md" --nar-calls nar-calls >/dev/null 2>&1
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/dial-pr.jsonl --tag $1 --scen doc16k \
    --rounds 3 --unit fp-bench --disk sda --corpus "corpus/**/*.md" --nar-calls nar-calls >/dev/null 2>&1
  python3 -I - "$1" <<'EOF' | tee -a $R
import json, statistics as st, sys, collections
d = collections.defaultdict(list)
for l in open("runs/dial-pr.jsonl"):
    r = json.loads(l)
    if r["tag"] == sys.argv[1] and r.get("seconds") is not None:
        d[r["scen"]].append(r["seconds"])
print(f"prompts {sys.argv[1]} (median s): " + "  ".join(f"{k} {round(st.median(v), 2)}" for k, v in d.items()))
EOF
}
sized() {  # tag freed-MiB: the largest MoE cache that survives the probe, from 1500 + freed + 150 down in 150 steps
  local f=$2 mc
  for mc in $((1500 + f)) $((1500 + f - 150)) $((1500 + f - 300)) $((1500 + f - 450)) $((1500 + f - 600)); do
    [ $mc -lt 1500 ] && mc=1500
    srv "$1-mc$mc" $mc && probe "$1-mc$mc" && { MC=$mc; log "$1: MoE cache $mc MiB"; return 0; }
  done
  MC=; log "$1: no MoE cache size survived"; return 1
}
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }

SWAP0=$(swap_used); log "start part 2 $(date '+%F %T'), swap used $SWAP0 MiB"
BASEU=${BASEU:?set BASEU}; DUBN=${DUBN:?set DUBN}; log "BASEU $BASEU MiB, draft ubatch $DUBN"
sudo systemctl stop qwen4-server

# 2. combined, sized, measured
combo() {  # tag ctx
  defaults; DUB=(--spec-draft-n-ubatch $DUBN); DKV=(-ctkd q4_0 -ctvd q4_0); KVU=(-kvu); CTX=(-c $2)
  srv "$1-at1500" 1500 || return 1
  local freed=$((BASEU - $(used)))
  log "$1: frees $freed MiB at cache 1500"
  sized "$1" $freed && decode "$1" && prompts "$1"
}
combo v64 65536; MC64=$MC
combo v96 98304; MC96=$MC

# 3. CPU share on v96
if [ -n "$MC96" ]; then
  for sh in 0.95 0.97; do
    defaults; DUB=(--spec-draft-n-ubatch $DUBN); DKV=(-ctkd q4_0 -ctvd q4_0); KVU=(-kvu); CTX=(-c 98304)
    SHARE=$sh; srv "v96-share$sh" $MC96 && decode "v96-share$sh"
  done
fi

# 4. pinned experts on v96 (or base cache if v96 failed)
v96() { defaults; DUB=(--spec-draft-n-ubatch $DUBN); DKV=(-ctkd q4_0 -ctvd q4_0); KVU=(-kvu); CTX=(-c 98304); }
MCP=${MC96:-1500}; v96; LM=none
S0=$(swap_used); log "pinned: swap used before $S0 MiB"
( while sleep 5; do
    [ -f runs/dial-pinned.done ] && exit 0
    if [ $(( $(swap_used) - S0 )) -gt 64 ]; then
      sudo systemctl stop fp-bench; echo "pinned: SWAP GREW to $(swap_used) MiB, server stopped" >> $R; exit 0
    fi
  done ) &
WATCH=$!
if ! { srv v96-pinned $MCP && probe v96-pinned; }; then MCP=$((MCP - 300)); v96; LM=none; srv v96-pinned-mc$MCP $MCP && probe v96-pinned-mc$MCP; fi \
  && decode v96-pinned && prompts v96-pinned
touch runs/dial-pinned.done; wait $WATCH 2>/dev/null
log "pinned: swap used after $(swap_used) MiB, $(free -m | awk '/^Mem:/ {print "mem available " $7 " MiB"}')"
stop

# 6. threads on v96
v96; ENVS=(-E GOMP_SPINCOUNT=10000000); srv v96-spin ${MC96:-1500} && decode v96-spin
v96; EXTRA=(--cpu-range 0-11 --cpu-strict 1 --cpu-range-batch 0-11); srv v96-pin12 ${MC96:-1500} && decode v96-pin12

stop
log "swap used at the end $(swap_used) MiB (start $SWAP0)"
sudo systemctl reset-failed qwen4-server 2>/dev/null
sudo systemd-run --unit qwen4-server --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
  /opt/llama/serve-fp-mtp.sh "$M" --moe-cache-mib 1500
for i in $(seq 1 600); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
log "qwen4-server: $(curl -s localhost:8080/health)"
log "done $(date '+%F %T')"

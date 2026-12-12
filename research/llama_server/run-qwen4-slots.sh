#!/bin/bash
# Plan 4: more slots? qwen4-server modes fast and lean at -np 2 (as deployed), 3, 4 and 6, owner 2026-12-08
# ("test both for 3,4,6 slots, with safety kill switch"). Agent / coding use (OpenCode's main agent + subagents).
#   fast-N: qwen4-fast.sh -np N (one 96k pool shared by all slots, pinned experts).
#   lean-N: qwen4-lean.sh -np N; for N >= 3 with fast's KV and draft settings (-kvu -c 98304, draft ubatch 256, draft
#           KV q4_0, MoE cache 2024), i.e. fast without pinning: split per slot, 131072 / N leaves < 44k per slot, too
#           small for a 60k OpenCode session, and one 128k pool (-kvu -c 131072) did not start (attempt 1: the MTP
#           context's compute buffer, 993 MiB at draft ubatch 1024, did not fit at MoE cache 1500 or 1200).
# Per config (fresh server on :8081): conc.py, k requests at once (k = 1, 2, N; 6 also 4), 2 reps, 512 tokens greedy;
# then the busy survival probe: a 61.7k-token prompt while N-1 other slots decode, then an edit + code decode. If a
# config does not start or dies in the probe, it is tried once more with the MoE cache 300 MiB smaller.
# Kill switch (watcher every 2 s, from before the server starts): stops the server if swap grows > 64 MiB, RAM available
# < 1024 MiB, GPU >= 87 C or a reading fails, and ends the whole run (since v0.4.27; the recorded run never fired it);
# `touch ~/fp-bench/runs/slots.STOP` does the same by hand. The unit has MemoryMax 26 GiB, no swap,
# RuntimeMaxSec 2400. On any exit, qwen4-server is started again in mode fast (qwen4-mode fast).
# -> runs/slots.result, runs/slots-conc.jsonl, runs/slots-probe.jsonl
# Record of a past run: mode lean was removed in v0.4.29 (owner 2026-12-09, "remove the lean"); to rerun its lean
# configs, take qwen4-lean.sh from git history (v0.4.28) into ~/fp-bench.
set -u; cd ~/fp-bench
R=runs/slots.result; C=runs/slots-conc.jsonl; P=runs/slots-probe.jsonl; STOP=runs/slots.STOP; KILL=runs/slots.killed
for f in $R $C $P; do [ -e $f ] && { echo "$f exists: move it to the Trash first"; exit 1; }; done
[ -e $STOP ] && { echo "$STOP exists: move it to the Trash first"; exit 1; }
U=http://127.0.0.1:8081
log() { echo "$*" | tee -a $R; }
swap_used() { free -m | awk '/^Swap:/ {print $3}'; }
mem_avail() { free -m | awk '/^Mem:/ {print $7}'; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
gpu_temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
stop() { sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3; }
restore() {
  [ -n "${WATCH:-}" ] && kill $WATCH 2>/dev/null
  stop; log "restore: $(/opt/llama/qwen4-mode fast | tr '\n' ' ')"; log "done $(date '+%F %T')"
}
trap restore EXIT
killswitch() {  # tag: the kill switch; also records the lowest RAM available and highest VRAM of the config
  local s0; s0=$(swap_used)
  while sleep 2; do
    local sw ma vr gt; sw=$(swap_used); ma=$(mem_avail); vr=$(vram); gt=$(gpu_temp)
    echo "$1 $ma $vr" >> runs/slots.watch
    local why=""
    [[ "$sw" =~ ^[0-9]+$ && "$ma" =~ ^[0-9]+$ ]] || { why="free unreadable ($sw / $ma)"; sw=$s0; ma=99999; }
    [ -e $STOP ] && why="STOP file"
    [ $((sw - s0)) -gt 64 ] && why="swap grew to $sw MiB"
    [ "$ma" -lt 1024 ] && why="RAM available $ma MiB"
    [[ "$gt" =~ ^[0-9]+$ ]] || { why="GPU temperature unreadable ($gt)"; gt=0; }
    [ "$gt" -ge 87 ] && why="GPU $gt C"
    [ -n "$why" ] && { echo "$why" > $KILL; sudo systemctl stop fp-bench; echo "$1: KILL SWITCH: $why" | tee -a $R; exit 0; }
  done
}
serve() {  # tag script N mc kvu
  stop
  # shellcheck disable=SC2086
  sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    -p RuntimeMaxSec=2400 /opt/llama/$2 --port 8081 -np $3 --moe-cache-mib $4 $5
  for i in $(seq 1 900); do
    curl -sf $U/health >/dev/null && { log "$1: up, vram $(vram) MiB, RAM available $(mem_avail) MiB, swap $(swap_used) MiB"; return 0; }
    systemctl is-active -q fp-bench || { log "$1: DID NOT START: $(journalctl -u fp-bench -n 40 --no-pager -o cat | grep -iE 'error|out of memory|fail' | tail -2 | tr '\n' ' ')"; return 1; }
    sleep 1
  done
  log "$1: NOT HEALTHY"; return 1
}
alive() { sleep 2; curl -sf $U/health >/dev/null; }
probe() {  # tag N: 60k prompt while N-1 slots decode, then edit + code
  python3 -I conc.py --url $U --out $P --tag $1-busy --k $(($2 - 1)) --reps 1 >/dev/null 2>&1 &
  local bg=$!
  python3 -I client.py --url $U --out $P --tag $1 --scen doc60k --rounds 1 --corpus "corpus/**/*.md" --nar-calls nar-calls >/dev/null 2>&1 \
    || log "$1: the 60k request failed (client exit $?)"
  wait $bg
  python3 -I decode.py --url $U --out $P --tag $1-after --scen edit code --runs 1 >/dev/null 2>&1 \
    || log "$1: the edit + code requests failed (decode exit $?)"
  alive
}
run() {  # tag script N mc kvu
  local tag=$1 ks
  rm_kill
  killswitch $tag & WATCH=$!                       # on from before the start: the model load is watched too
  serve "$@" || { kill $WATCH 2>/dev/null; [ -e $KILL ] && return 2; return 1; }   # a kill during the load ends it as a kill
  case $3 in 2) ks="1 2";; 6) ks="1 2 4 6";; *) ks="1 2 $3";; esac
  python3 -I conc.py --url $U --out $C --tag $tag --k $ks --reps 2 | tee -a $R
  [ -e $KILL ] && { kill $WATCH 2>/dev/null; return 2; }
  if probe $tag $3; then
    log "$tag: SURVIVED the busy 60k probe; $(python3 -I -c "
import json,sys
r=[json.loads(l) for l in open(sys.argv[1])]
d=[x for x in r if x['tag']==sys.argv[2]]; b=[x for x in r if x['tag']==sys.argv[2]+'-busy' and x.get('summary')]
a=[x for x in r if x['tag']==sys.argv[2]+'-after']
print('doc60k', d[-1].get('prompt_n') if d else None, 'tokens', d[-1].get('seconds') if d else None, 's;',
      'others', (b[-1]['agg_tok_s'], 'agg tok/s', b[-1]['errors'], 'errors') if b else '-', '; after',
      ', '.join(f\"{x['scen']} {x['tok_s']:.1f}\" for x in a))
" $P $tag)"
  else
    log "$tag: DIED in the busy 60k probe: $(journalctl -u fp-bench -n 60 --no-pager -o cat | grep -iE 'error|out of memory|fail' | tail -2 | tr '\n' ' ')"
    kill $WATCH 2>/dev/null; [ -e $KILL ] && return 2; return 1
  fi
  kill $WATCH 2>/dev/null; wait $WATCH 2>/dev/null
  log "$tag: lowest RAM available $(awk -v t=$tag '$1 == t {print $2}' runs/slots.watch | sort -n | head -1) MiB, highest VRAM $(awk -v t=$tag '$1 == t {print $3}' runs/slots.watch | sort -n | tail -1) MiB, swap $(swap_used) MiB"
  [ -e $KILL ] && return 2; return 0
}
rm_kill() { [ -e $KILL ] && mv $KILL "$KILL.$(date +%s)"; return 0; }
log "start $(date '+%F %T'), swap used $(swap_used) MiB, RAM available $(mem_avail) MiB"
sudo systemctl stop qwen4-server
LEANKV="-kvu -c 98304 --spec-draft-n-ubatch 256 -ctkd q4_0 -ctvd q4_0"
for cfg in "lean|2|1500|" "lean|3|2024|$LEANKV" "lean|4|2024|$LEANKV" "lean|6|2024|$LEANKV" \
           "fast|2|2024|" "fast|3|2024|" "fast|4|2024|" "fast|6|2024|"; do
  IFS='|' read -r m n mc extra <<< "$cfg"
  [ -e $STOP ] && { log "STOP file: run ended"; break; }
  run $m-np$n qwen4-$m.sh $n $mc "$extra"; rc=$?
  [ $rc = 2 ] && { log "$m-np$n: kill switch fired: run ended"; break; }   # no retry or next config after a kill
  if [ $rc = 1 ] && [ ! -e $STOP ]; then
    log "$m-np$n: retry with MoE cache $((mc - 300)) MiB"
    run $m-np$n-mc$((mc - 300)) qwen4-$m.sh $n $((mc - 300)) "$extra"
  fi
done
stop

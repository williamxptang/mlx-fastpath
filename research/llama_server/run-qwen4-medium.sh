#!/bin/bash
# Plan 4: a medium mode with 10-15 GB RAM free, owner 2026-12-08 ("make the medium free RAM about 10~15GB, a true mix of
# lean and fast"; "Go, test it"). qwen4-medium.sh (v0.4.23; the runs used its commands as qwen4-medium-lock.sh,
# runs medium and medium2 before the LLAMA_MOE_CACHE_DIRECT_IO line) = the medium before it (experts through the page
# cache, 4 slots sharing one 96k pool) with the most used experts locked in RAM by expert_lock.py, picked from the MoE cache trace
# (runs/moe-trace.bin, agent / coding decode):
#   lock0  = nothing locked (today's medium);  lock8 = 8 GiB (84 % of the trace's decode uses);  lock11 = 11 GiB (93 %).
# The trace is from the same kind of work as the decode tests here, so its coverage is in-sample.
# Per config: page cache dropped first (each starts cold), fresh server on :8081, then
#   1. conc.py, k = 1, 2, 4 requests at once, 2 reps, 512 tokens greedy;
#   2. the slot test's busy probe: a 61.7k-token prompt while 3 other slots decode, then an edit + code decode;
#   3. pressure: another program (unit fp-hog) takes the RAM that shows as free, down to 4 GiB available; then a code
#      + edit decode and the new4k prompt (4k tokens) -- what the speed is once the free RAM is really used.
# SSD reads (the model's disk) are logged per phase. Kill switch as in run-qwen4-slots.sh (every 2 s: swap grows > 64 MiB, RAM
# available < 1024 MiB, GPU >= 87 C, a failed reading, or `touch "$B/runs/medium.STOP"`, the bench folder below); it ends the whole run. Server unit:
# MemoryMax 26 GiB, no swap, RuntimeMaxSec 2400, LimitMEMLOCK infinity. On any exit the hog is stopped and qwen4-server
# is started again in mode fast. -> runs/medium.result, runs/medium-{conc,probe,press}.jsonl
# usage: run-qwen4-medium.sh [name [tag|pairs|where ...]]: name replaces "medium" in the file names; each config is a
# tag, a pairs file ("none": nothing locked) and where the locker runs: "in" (in the server's unit, as
# qwen4-medium.sh does it; default) or "own" (its own unit fp-lock, MemoryMax 12 GiB, started before the server so
# the locked pages are charged to it and not to the server's 26 GiB). Rerun 2026-12-08 (owner "Yes, retest lock11"):
#   run-qwen4-medium.sh medium2 "lock11own|$HOME/fp-bench/runs/lock-pairs-11.json|own"
# (all three configs of the first run hit the server unit's 26 GiB cap; lock11 "in" re-read experts from the SSD).
# medium2 collapsed the same way with the server at 15 GB: the cause was the fork's MoE cache switching to direct I/O
# (qwen4-medium.sh now sets LLAMA_MOE_CACHE_DIRECT_IO=0). Rerun with it off:
#   run-qwen4-medium.sh medium3 "lock11in|$HOME/fp-bench/runs/lock-pairs-11.json|in" \
#                               "lock11own|$HOME/fp-bench/runs/lock-pairs-11.json|own"
# Since 2026-12-09 the models live on the Sabrent NVMe (owner: "we use Sabrent as AI model Staging drive from now on");
# the runs above read them from the EVO (SATA). The run takes the model file from qwen4-medium.sh (the file the server
# serves) and counts the SSD reads on the disk that holds it (adding the NVMe renamed the sdX disks).
#   run-qwen4-medium.sh medium4                     (lock0, lock8, lock11 from the Sabrent)
# Since v0.4.29 the mode is called "lite" (qwen4-lite.sh, the same script renamed); this run keeps its name and its
# file names (runs/medium*), which results.md cites.
# Patch D (v0.4.31): $LITE picks the server script (default $B/qwen4-lite.sh, its model is the one measured),
# and a config's optional 4th field is an environment setting for the server; the start line logs the server unit's
# environment (readpath1/2 logged an empty field there instead: llama-server's info lines do not reach the journal). A/B of the read-ahead with the patched binary (build-fp-d):
#   sed 's#/build-fp/bin/#/build-fp-d/bin/#' ~/fp-bench/qwen4-lite.sh > ~/fp-bench/qwen4-lite-d.sh
#   LITE=~/fp-bench/qwen4-lite-d.sh run-qwen4-medium.sh readpath1 "lock0off|none|in|LLAMA_MOE_CACHE_WILLNEED=0" \
#     "lock0on|none|in|LLAMA_MOE_CACHE_WILLNEED=1" "lock11off|$HOME/fp-bench/runs/lock-pairs-11.json|in|LLAMA_MOE_CACHE_WILLNEED=0" \
#     "lock11on|$HOME/fp-bench/runs/lock-pairs-11.json|in|LLAMA_MOE_CACHE_WILLNEED=1"
# The examples above ran with the bench in ~/fp-bench; since 2026-12-09 it is $B ("AI Staging", a path with a
# space: quote it, e.g. "lock11|$B/runs/lock-pairs-11.json|in").
# DIAG=1 (v0.4.32, owner "Diagnose the real limit"): diag-sample.sh records the kernel's reclaim, the unit's cgroup,
# memory / io stall time, the drive and the server threads' states once a second during "edit + code after it" (RAM
# free) and "pressure code + edit" -> runs/$N-<tag>-{free,press}.diag, and perf samples the server's CPU for 30 s of the
# pressure phase -> runs/$N-<tag>-press.perf.txt (perf report); diag_summary.py turns them into rates:
#   DIAG=1 run-qwen4-medium.sh diag1 "lock0|none|in" "lock11|$HOME/fp-bench/runs/lock-pairs-11.json|in"
#   (as it ran, from the old bench folder; now "lock11|$B/runs/lock-pairs-11.json|in" with $B quoted, see below)
# Lock plans belong to one model file (v0.4.36: expert_lock.py refuses another file's plan): lock-pairs-{4..14}.json
# are UD-Q4_K_XL's, lock-pairs-iq4xs-11.json UD-IQ4_XS's (both ranked on the trace recorded on UD-Q4_K_XL). With no
# configs the run measures nothing locked ("lock0") and the lock list of the server script it runs ("locklite": the
# deployed <pc>/EVO/llama.cpp/server/qwen4-lite-lock.json for qwen4-lite.sh); before v0.4.38 the default was lock0, lock8 and lock11
# with the UD-Q4_K_XL plans.
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}    # the bench folder (owner 2026-12-09: in AI Staging, not the system drive)
set -u; cd "$B" || exit 1
N=${1:-medium}; shift $(( $# > 0 ? 1 : 0 ))
R=runs/$N.result; C=runs/$N-conc.jsonl; P=runs/$N-probe.jsonl; Q=runs/$N-press.jsonl
STOP=runs/$N.STOP; KILL=runs/$N.killed; W=runs/$N.watch
for f in $R $C $P $Q; do [ -e $f ] && { echo "$f exists: move it to the Trash first"; exit 1; }; done
[ -e $STOP ] && { echo "$STOP exists: move it to the Trash first"; exit 1; }
U=http://127.0.0.1:8081
log() { echo "$*" | tee -a $R; }
swap_used() { free -m | awk '/^Swap:/ {print $3}'; }
mem_avail() { free -m | awk '/^Mem:/ {print $7}'; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
gpu_temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
read_mib() { awk '{print int($3 * 512 / 1048576)}' /sys/block/$DISK/stat; }        # MiB read from the model's disk
mlocked() { awk '/^Mlocked:/ {print int($2 / 1024)}' /proc/meminfo; }
stop() { sudo systemctl stop fp-bench fp-hog fp-lock 2>/dev/null; sudo systemctl reset-failed fp-bench fp-hog fp-lock 2>/dev/null; sleep 3; }
restore() {
  [ -n "${WATCH:-}" ] && kill $WATCH 2>/dev/null
  stop; log "restore: $(<pc>/EVO/llama.cpp/server/qwen4-mode fast | tr '\n' ' ')"; log "done $(date '+%F %T')"
}
trap restore EXIT
killswitch() {  # tag
  local s0; s0=$(swap_used)
  while sleep 2; do
    local sw ma vr gt; sw=$(swap_used); ma=$(mem_avail); vr=$(vram); gt=$(gpu_temp)
    echo "$1 $ma $vr" >> $W
    local why=""
    [[ "$sw" =~ ^[0-9]+$ && "$ma" =~ ^[0-9]+$ ]] || { why="free unreadable ($sw / $ma)"; sw=$s0; ma=99999; }
    [ -e $STOP ] && why="STOP file"
    [ $((sw - s0)) -gt 64 ] && why="swap grew to $sw MiB"
    [ "$ma" -lt 1024 ] && why="RAM available $ma MiB"
    [[ "$gt" =~ ^[0-9]+$ ]] || { why="GPU temperature unreadable ($gt)"; gt=0; }
    [ "$gt" -ge 87 ] && why="GPU $gt C"
    [ -n "$why" ] && { echo "$why" > $KILL; sudo systemctl stop fp-bench fp-hog fp-lock; echo "$1: KILL SWITCH: $why" | tee -a $R; exit 0; }
  done
}
serve() {  # tag pairs where [env]
  stop
  sync; echo 1 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  local t0=$SECONDS d0 pairs=$2; d0=$(read_mib); START=$(date +%s)
  if [ "$3" = own ] && [ "$2" != none ]; then
    local lockf=runs/$N-$1.lock; gio trash -f $lockf
    sudo systemd-run --quiet --unit fp-lock --uid "$USER" --gid "$USER" -p MemoryMax=12G -p MemorySwapMax=0 \
      -p LimitMEMLOCK=infinity /usr/bin/python3 -I <pc>/EVO/llama.cpp/server/expert_lock.py lock --gguf "$MODEL" --pairs "$2" \
      --ready "$B/$lockf"
    for i in $(seq 1 300); do [ -s $lockf ] && break; systemctl is-active -q fp-lock || break; sleep 1; done
    [ -s $lockf ] || { log "$1: LOCKER FAILED: $(journalctl -u fp-lock -n 5 --no-pager -o cat | tr '\n' ' ')"; return 1; }
    log "$1: own-unit lock $(cat $lockf), fp-lock memory $(( $(systemctl show -p MemoryCurrent --value fp-lock) >> 20 )) MiB"
    pairs=none
  fi
  sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    -p RuntimeMaxSec=2400 -p LimitMEMLOCK=infinity -E "QWEN4_LOCK_PAIRS=$pairs" ${4:+-E "$4"} "$LITE" --port 8081
  for i in $(seq 1 900); do
    curl -sf $U/health >/dev/null && { log "$1: up in $((SECONDS - t0)) s, read $(( $(read_mib) - d0 )) MiB, $(journalctl -u fp-bench --since "@$START" --no-pager -o cat | grep 'expert lock:' | tail -1)${4:+, env $4 (unit: $(systemctl show -p Environment --value fp-bench))}, mlocked $(mlocked) MiB, vram $(vram) MiB, RAM available $(mem_avail) MiB, swap $(swap_used) MiB"; return 0; }
    systemctl is-active -q fp-bench || { log "$1: DID NOT START: $(journalctl -u fp-bench -n 40 --no-pager -o cat | grep -iE 'error|out of memory|fail' | tail -2 | tr '\n' ' ')"; return 1; }
    sleep 1
  done
  log "$1: NOT HEALTHY"; return 1
}
alive() { sleep 2; curl -sf $U/health >/dev/null; }
diag_on() {  # tag phase: with DIAG set, sample until diag_off (perf too in the pressure phase)
  [ -n "${DIAG:-}" ] || return 0
  local pid; pid=$(systemctl show -p MainPID --value fp-bench)
  DIAG_OUT=runs/$N-$1-$2.diag; PERF_OUT=""
  sudo bash "$B/diag-sample.sh" $pid fp-bench $DISK "$B/$DIAG_OUT" & DIAG_BG=$!
  if [ "$2" = press ]; then
    PERF_OUT=runs/$N-$1-$2.perf
    sudo perf record -q -F 99 -g -p $pid -o $PERF_OUT -- sleep 30 >/dev/null 2>&1 & PERF_BG=$!
  fi
}
diag_off() {
  [ -n "${DIAG:-}" ] || return 0
  sudo touch $DIAG_OUT.stop; wait $DIAG_BG; sudo gio trash -f $DIAG_OUT.stop
  if [ -n "$PERF_OUT" ]; then
    wait $PERF_BG
    sudo perf report -i $PERF_OUT --stdio --no-children --sort comm,dso,sym --percent-limit 0.5 2>/dev/null \
      | head -300 > $PERF_OUT.txt
    sudo gio trash -f $PERF_OUT $PERF_OUT.old
  fi
  sudo chown "$USER:$USER" runs/$N-* 2>/dev/null
}
phase() {  # tag what command...: run it, log its seconds and SSD reads
  local tag=$1 what=$2 t0=$SECONDS d0; shift 2; d0=$(read_mib)
  timeout 1200 "$@" >/dev/null 2>&1; local rc=$?                # 124: timed out
  log "$tag: $what took $((SECONDS - t0)) s, exit $rc, read $(( $(read_mib) - d0 )) MiB from the SSD"
}
hog() {  # tag: take the RAM that shows as free, down to 4 GiB available
  local mib=$(( $(mem_avail) - 4096 ))
  [ $mib -lt 512 ] && { log "$1: pressure: only $(mem_avail) MiB available, no hog"; return 0; }
  sudo systemd-run --quiet --unit fp-hog --uid "$USER" --gid "$USER" -p MemoryMax=$(( (mib + 512) * 1048576 )) \
    -p MemorySwapMax=0 -p RuntimeMaxSec=1800 /usr/bin/python3 -I -c "
import sys, time
n = int(sys.argv[1]) << 20
b = bytearray(n); b[::4096] = b'\1' * len(range(0, n, 4096))
open(sys.argv[2], 'w').write('ok')
time.sleep(1800)" $mib "$B/$HOG"
  for i in $(seq 1 120); do [ -s $HOG ] && break; sleep 1; done
  log "$1: pressure: hog holds $mib MiB, RAM available $(mem_avail) MiB, mlocked $(mlocked) MiB, swap $(swap_used) MiB"
}
run() {  # tag pairs where [env]
  local tag=$1
  [ -e $KILL ] && mv $KILL "$KILL.$(date +%s)"
  HOG=runs/$N-$tag.hog; gio trash -f $HOG
  killswitch $tag & WATCH=$!                       # on from before the start: the model load is watched too
  serve "$@" || { kill $WATCH 2>/dev/null; [ -e $KILL ] && return 2; return 1; }   # a kill during the load ends it as a kill
  python3 -I conc.py --url $U --out $C --tag $tag --k 1 2 4 --reps 2 | tee -a $R
  [ -e $KILL ] && { kill $WATCH 2>/dev/null; return 2; }
  python3 -I conc.py --url $U --out $P --tag $tag-busy --k 3 --reps 1 >/dev/null 2>&1 &
  local bg=$!
  phase $tag "busy doc60k" python3 -I client.py --url $U --out $P --tag $tag --scen doc60k --rounds 1 \
    --corpus "corpus/**/*.md" --nar-calls nar-calls
  wait $bg
  diag_on $tag free
  phase $tag "edit + code after it" python3 -I decode.py --url $U --out $P --tag $tag-after --scen edit code --runs 1
  diag_off
  alive || { log "$tag: DIED in the busy 60k probe"; kill $WATCH 2>/dev/null; [ -e $KILL ] && return 2; return 1; }
  log "$tag: server unit memory $(( $(systemctl show -p MemoryCurrent --value fp-bench) >> 20 )) MiB; before pressure lowest RAM available $(awk -v t=$tag '$1 == t {print $2}' $W | sort -n | head -1) MiB, highest VRAM $(awk -v t=$tag '$1 == t {print $3}' $W | sort -n | tail -1) MiB"
  hog $tag
  diag_on $tag press
  phase $tag "pressure code + edit" python3 -I decode.py --url $U --out $Q --tag $tag-press --scen code edit --runs 1
  diag_off
  phase $tag "pressure new4k" python3 -I client.py --url $U --out $Q --tag $tag-press --scen new4k --rounds 1 \
    --corpus "corpus/**/*.md" --nar-calls nar-calls
  alive || log "$tag: DIED under pressure"
  sudo systemctl stop fp-hog 2>/dev/null
  kill $WATCH 2>/dev/null; wait $WATCH 2>/dev/null
  log "$tag: swap $(swap_used) MiB at the end"
  [ -e $KILL ] && return 2; return 0
}
log "start $(date '+%F %T'), swap used $(swap_used) MiB, RAM available $(mem_avail) MiB"
sudo systemctl stop qwen4-server
LITE=${LITE:-"$B/qwen4-lite.sh"}                                  # the server script
MODEL=$(sed -n 's/^M="\(.*\)"$/\1/p' "$LITE")                                  # the file the server serves
LOCKS=$(sed -n 's/^PAIRS=${QWEN4_LOCK_PAIRS:-\(.*\)}$/\1/p' "$LITE")             # the lock list it locks
DISK=$(lsblk -no PKNAME "$(findmnt -no SOURCE --target "$MODEL")")
[ -r "$MODEL" ] && [ -r /sys/block/$DISK/stat ] || { log "model $MODEL or its disk ($DISK) not found"; exit 1; }
log "model $MODEL on $DISK ($(cat /sys/block/$DISK/device/model 2>/dev/null | xargs))"
[ $# -eq 0 ] && set -- "lock0|none|in" "locklite|$LOCKS|in"
for cfg in "$@"; do
  IFS='|' read -r tag pairs where env <<< "$cfg"
  [ -e $STOP ] && { log "STOP file: run ended"; break; }
  run "$tag" "$pairs" "${where:-in}" ${env:+"$env"}
  [ $? = 2 ] && { log "$tag: kill switch fired: run ended"; break; }   # no next config after a kill
done
stop

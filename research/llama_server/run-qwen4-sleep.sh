#!/bin/bash
# Plan 4 part C6: what a GPU hand-over costs on Qwen4 with --sleep-mode context (Patch E, owner 2026-12-09: "Go, with
# both extras"). For each mode (lite, fast): the mode script exactly as the read-aloud app runs it (server/qwen4-<mode>.sh), with
# only the binary swapped for build-sleep's and --port 8081 --sleep-idle-seconds 3600 --sleep-mode context -lv 4
# appended, as unit fp-bench (26 GiB cap, no swap, memlock for lite's expert lock). sleep_probe.py then runs a 36k-token
# conversation, POST /sleep, a 4.3 GB allocation by another program (Breeze's size), the wake, the same conversation
# again, and a wake with the GPU full (503 expected). A swap growth over 64 MiB stops the server.
# Needs PC-02's GPU (the GPU must be free first); leaves qwen4-server and the read-aloud app's units alone. -> runs/ctxsleep/<mode>.jsonl, runs/ctxsleep/qwen4.result
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}    # the bench folder (owner 2026-12-09: in AI Staging, not the system drive)
set -u; cd "$B" || exit 1
LIVE_BIN=<pc>/EVO/llama.cpp/source/build-fp/bin/llama-server
SLEEP_BIN=<pc>/EVO/llama.cpp/source/build-sleep/bin/llama-server
OUT=runs/ctxsleep; R=$OUT/qwen4.result
for f in "$R" "$OUT/lite.jsonl" "$OUT/fast.jsonl"; do [ -e "$f" ] && { echo "$f exists: move it to the Trash first"; exit 1; }; done
mkdir -p "$OUT"
U=http://127.0.0.1:8081
log() { echo "$*" | tee -a "$R"; }
swap_used() { free -m | awk '/^Swap:/ {print $3}'; }
stop() { sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3; }
kill_hogs() { pkill -f "fp-sleep-probe-hog" && log "a GPU hog of the probe was left running: killed"; }   # the probe's other program
# on any exit (an error, a server that never came up, Ctrl-C): the server and the probe's hog leave the shared GPU
trap 'stop; kill_hogs' EXIT
serve() {  # mode
  local s="$OUT/qwen4-$1-sleepbin.sh"
  sed "s#$LIVE_BIN#$SLEEP_BIN#" "<pc>/EVO/llama.cpp/server/qwen4-$1.sh" > "$s"
  [ "$(grep -c "$SLEEP_BIN" "$s")" = 1 ] && ! grep -q "$LIVE_BIN" "$s" || { log "$1: the binary swap did not take"; return 1; }
  stop
  curl -sf $U/health >/dev/null && { log "$1: something already answers on $U, not this run's server: stopped"; return 1; }
  sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    -p LimitMEMLOCK=infinity -p "WorkingDirectory=$B" /bin/bash "$B/$s" --port 8081 --sleep-idle-seconds 3600 --sleep-mode context -lv 4
  for i in $(seq 1 900); do
    curl -sf $U/health >/dev/null && { log "$1: up in $i s, swap used $(swap_used) MiB"; return 0; }
    systemctl is-active -q fp-bench || { log "$1: DID NOT START"; return 1; }; sleep 1
  done
  log "$1: NOT HEALTHY"; return 1
}

SWAP0=$(swap_used); log "start $(date '+%F %T'), swap used $SWAP0 MiB, binary $SLEEP_BIN"
for mode in lite fast; do
  serve $mode || continue
  ( while sleep 5; do systemctl is-active -q fp-bench || exit 0
      [ $(( $(swap_used) - SWAP0 )) -gt 64 ] && { sudo systemctl stop fp-bench; echo "SWAP GREW to $(swap_used) MiB, server stopped" >> "$R"; exit 0; }
    done ) &
  pid=$(systemctl show -p MainPID --value fp-bench)
  python3 -I sleep_probe.py --url $U --pid "$pid" --tokens 36000 --corpus "corpus/**/*.md" > "$OUT/$mode.jsonl" 2> "$OUT/$mode.err"
  log "$mode: $(tail -1 "$OUT/$mode.jsonl")"
  kill_hogs
  sudo journalctl -u fp-bench --no-pager -o cat | grep -E "model buffer size|contexts freed|woke with|cannot wake|expert lock" > "$OUT/$mode-server.txt"
  stop; wait
done
log "swap used at the end $(swap_used) MiB (start $SWAP0); done $(date '+%F %T')"

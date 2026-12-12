#!/bin/bash
# Diagnosis sampler for the medium/lite pressure test (run-qwen4-medium.sh with DIAG=1), owner 2026-12-09 ("Diagnose
# the real limit"): where does the server's time go when another program has taken the RAM? One line a second, until
# the file OUT.stop exists (run as root: it reads the kernel stacks of the server's threads):
#   vm.*   /proc/vmstat counters: reclaim scans and steals by kswapd and in the faulting threads (direct), allocation
#          stalls, major faults, file refaults (pages read again soon after reclaim), swap in/out
#   cg.*   the server unit's cgroup: its own reclaim counters, major faults, refaults, file/anon bytes, times it hit
#          its MemoryMax (cg.max_events), its memory now (cg.current)
#   psi.*  /proc/pressure/{memory,io}: total microseconds some / all tasks stalled
#   disk.* /sys/block/DISK/stat: reads completed, sectors read, requests in flight, busy ms, queue ms
#   thr.*  the server's threads by state (R running, D waiting uninterruptibly, S sleeping), and for each D thread
#          its top three kernel frames as stack=f1<f2<f3
# usage: diag-sample.sh PID UNIT DISK OUT
set -u
PID=$1 UNIT=$2 DISK=$3 OUT=$4
CG=/sys/fs/cgroup/system.slice/$UNIT.service
VM=" pgscan_kswapd pgscan_direct pgsteal_kswapd pgsteal_direct allocstall_normal allocstall_movable pgmajfault workingset_refault_file pswpin pswpout "
while [ ! -e "$OUT.stop" ] && kill -0 "$PID" 2>/dev/null; do
  l="t=$(date +%s.%N | cut -c1-14)"
  l+=" $(awk -v want="$VM" 'index(want, " " $1 " ") {printf "vm.%s=%s ", $1, $2}' /proc/vmstat)"
  l+=" $(awk '$1 ~ /^(pgscan|pgsteal|pgmajfault|workingset_refault_file|file|anon)$/ {printf "cg.%s=%s ", $1, $2}' $CG/memory.stat)"
  l+=" cg.max_events=$(awk '$1 == "max" {print $2}' $CG/memory.events) cg.current=$(cat $CG/memory.current)"
  for r in memory io; do
    l+=" $(awk -v r=$r '{sub("total=", "", $5); printf "psi.%s.%s=%s ", r, $1, $5}' /proc/pressure/$r)"
  done
  l+=" $(awk '{printf "disk.reads=%s disk.sectors=%s disk.inflight=%s disk.busy_ms=%s disk.queue_ms=%s", $1, $3, $9, $10, $11}' /sys/block/$DISK/stat)"
  nR=0; nD=0; nS=0; stacks=""
  for t in /proc/$PID/task/*; do
    s=$(sed 's/.*) //' $t/stat 2>/dev/null | cut -d' ' -f1)
    case "$s" in
      R) nR=$((nR + 1));;
      D) nD=$((nD + 1))
         stacks+=" stack=$(head -3 $t/stack 2>/dev/null | sed 's/^\[<[0-9a-f]*>\] //; s/+0x.*//' | paste -sd'<')";;
      *) nS=$((nS + 1));;
    esac
  done
  echo "$l thr.R=$nR thr.D=$nD thr.S=$nS$stacks" >> "$OUT"
  sleep 1
done

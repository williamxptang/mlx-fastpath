#!/bin/zsh
# PromptCache v3 proof on the M5 (2026-12-06): same scenarios as all.sh (scen.py), 5 rounds, 32 tokens each.
# Stacks: fastpath 0.1.13 cache / 0.1.13 no cache / 0.1.12 cache (same-session baseline), oMLX. 60 s gate before each.
eval "$(/opt/homebrew/bin/brew shellenv)"
V=<staging>/plan3-m5/v2; export TMPDIR=$V; PY=<venv>/bin; L=$V/all3.log
freegb() { vm_stat | awk '/page size of/ {p=$8} /Pages (free|inactive|speculative)/ {gsub("\\.","",$NF); s+=$NF} END {printf "%.1f", s*p/2^30}'; }
swapmb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }
gate() { local since=0 last=$(swapmb) t0=$(date +%s)
  while true; do f=$(freegb); s=$(swapmb); busy=$(pgrep -f "mlx-env/bin/python" | wc -l | tr -d ' ')
    grow=$(echo "$s > $last + 16" | bc); last=$s
    if [ "$(echo "$f >= 8" | bc)" = 1 ] && [ "$grow" = 0 ] && [ "$busy" = 0 ]; then
      [ $since = 0 ] && since=$(date +%s); [ $(( $(date +%s) - since )) -ge 60 ] && break
    else since=0; fi
    [ $(( $(date +%s) - t0 )) -ge 7200 ] && { echo "$(date +%T) gate gave up" >> $L; exit 2; }
    sleep 15; done
  echo "$(date +%T) gate open: free ${f}GB swap ${s}MB load $(sysctl -n vm.loadavg)" >> $L; }
fp() { pkg=$1; shift; gate; PYTHONPATH=$V/$pkg:$V taskpolicy -b nice -n 10 timeout 30m $PY/python $V/fp_client.py --out $V/results3.jsonl --kill-gb 6 "$@" > $V/$2.client.log 2>&1; echo "$2 done rc=$?: $(tail -1 $V/$2.client.log)" >> $L; sleep 10; }
echo "$(date +%T) start free $(freegb) GB swap $(swapmb) MB" >> $L
fp pkg0113 --tag fp0113
fp pkg0113 --tag fp0113-nocache --no-cache
fp pkg0112 --tag fp0112
gate; : > $V/omlx.mem.log; RES=3 $V/run.sh omlx > $V/omlx3.client.log 2>&1; echo "omlx done: $(tail -1 $V/omlx3.client.log)" >> $L
echo ALL-DONE >> $L

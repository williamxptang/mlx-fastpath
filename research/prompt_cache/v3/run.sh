#!/bin/zsh
# usage: run.sh <option> [client args...]   options: mlxlm | omlx | omlx-mtp   (fastpath runs in-process: fp_client.py)
# Starts one server (niced, capped), samples its process-tree footprint every 2 s, kills it on swap growth
# or footprint > 11 GB, runs client.py against it, stops it. Results: spike/results.jsonl, spike/<option>.mem.log
set -u
opt=$1; shift
SP="<staging>/plan3-m5/v2"; PY=<venv>/bin
MODEL=<staging>/plan3-m5/models/Qwen3.5-2B-oQ4e-mtp
OB=<staging>/plan3-m5/omlx-base; OM=<staging>/plan3-m5/omlx-models
case $opt in
  mlxlm)    port=8011; cmd=($PY/mlx_lm.server --model $MODEL --port $port --prompt-cache-bytes 1GB); name=$MODEL;;
  omlx|omlx-mtp) port=8013; name=Qwen3.5-2B-oQ4e-mtp
    [[ -d $OB/ssd-cache ]] && trash $OB/ssd-cache
    if [[ $opt == omlx-mtp ]]; then echo '{"version": 3, "models": {"Qwen3.5-2B-oQ4e-mtp": {"mtp_enabled": true}}}' > $OB/model_settings.json
    else echo '{"version": 3, "models": {}}' > $OB/model_settings.json; fi
    cmd=(/Applications/oMLX.app/Contents/MacOS/omlx-cli serve --model-dir $OM --base-path $OB --port $port --headless --paged-ssd-cache-dir $OB/ssd-cache --memory-guard-gb 4);;
esac
swap0=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
taskpolicy -b nice -n 10 timeout 60m "${cmd[@]}" > $SP/$opt.server.log 2>&1 &
spid=$!
tree() { local p=$1; echo $p; for c in $(pgrep -P $p); do tree $c; done; }
( peak=0; while kill -0 $spid 2>/dev/null; do
    fp=$(footprint $(tree $spid) 2>/dev/null | awk '/phys_footprint:/{v=$2; u=$3; if(u=="GB")v*=1024; if(u=="KB")v/=1024; s+=v} END{printf "%d", s}')
    sw=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
    [[ ${fp:-0} -gt $peak ]] && peak=$fp
    echo "$(date +%T) footprint_mb=$fp peak_mb=$peak swap_mb=$sw" >> $SP/$opt.mem.log
    if (( ${fp:-0} > 5632 )) || (( $(echo "$sw > $swap0 + 64" | bc) )); then
      echo "WATCHDOG KILL fp=$fp swap=$sw (start $swap0)" >> $SP/$opt.mem.log; pkill -TERM -P $spid; kill $spid; break; fi
    sleep 0.25; done ) &
wpid=$!
for i in {1..180}; do curl -sf http://127.0.0.1:$port/v1/models >/dev/null && break; sleep 2; done
echo "server up after ~$((i*2)) s" >> $SP/$opt.mem.log
nice -n 5 timeout 60m $PY/python -I <staging>/plan3-m5/v2/client.py --url http://127.0.0.1:$port --model "$name" --tag $opt --out $SP/results${RES:-}.jsonl "$@"
rc=$?
pkill -TERM -P $spid 2>/dev/null; kill $spid 2>/dev/null; wait $spid 2>/dev/null; kill $wpid 2>/dev/null
echo "client rc=$rc; $(tail -1 $SP/$opt.mem.log)"

#!/bin/bash
# Plan 4: MTP drafting on Qwen4 again, on today's live setup (serve-fp.sh: q8_0 KV, CPU share 0.9, ngram-map-k, Q4).
# The first test (run-qwen4-mtp.sh, f16 KV, no CPU share, MoE cache 1300) lost 15-30 %. This build also takes a list
# of drafters, so MTP can run together with the n-gram drafter. MTP's draft KV (q8_0) and compute buffer come out of
# the MoE cache: MC = the largest cache that starts, decodes and survives a 16k prompt with MTP on.
# Settings (fresh server each; decode.py chat / code / edit, 3 runs, 512 tokens):
#   live      ngram-map-k, MoE cache 2700 (qwen4-server today)
#   ngram-MC  ngram-map-k at MC (what the smaller cache alone costs)
#   mtp1/2    draft-mtp,ngram-map-k at MC, n-max 1 / 2
#   mtp3p     draft-mtp,ngram-map-k at MC, n-max 3, p-min 0.5
#   mtp1only  draft-mtp at MC, n-max 1
# -> runs/q4-mtp2-*.jsonl, runs/q4-mtp2.result; qwen4-server is stopped for the run and started again afterwards.
set -u; cd ~/fp-bench
M="<pc>/EVO/AI Staging/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
R=runs/q4-mtp2.result; gio trash -f $R
MTP=(--spec-type draft-mtp,ngram-map-k -ctkd q8_0 -ctvd q8_0)
serve() {  # moe-cache-MiB spec-args...
  sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3
  sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$M" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 -b 2048 -ub 1024 --cache-ram 2048 \
    --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --moe-cache-cpu-share 0.9 \
    --moe-cache-mib $1 "${@:2}"
  for i in $(seq 1 600); do
    curl -sf localhost:8081/health >/dev/null && return 0
    systemctl is-active -q fp-bench || { echo "mc$1 ${*:2}: DID NOT START" | tee -a $R; return 1; }; sleep 1
  done
  echo "mc$1: NOT HEALTHY" | tee -a $R; return 1
}
probe() {  # moe-cache-MiB: a decode (CUDA graphs) and a 16k prompt with MTP n-max 2 on
  serve $1 "${MTP[@]}" --spec-draft-n-max 2 || return 1
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/q4-mtp2-probe.jsonl --tag probe-$1 --scen code --runs 1 >/dev/null 2>&1
  python3 -I client.py --url http://127.0.0.1:8081 --out runs/q4-mtp2-probe.jsonl --tag probe-$1 --scen doc16k --rounds 1 \
    --corpus "corpus/**/*.md" --nar-calls nar-calls >/dev/null 2>&1
  sleep 2; curl -sf localhost:8081/health >/dev/null || { echo "mc$1: CRASHED IN THE PROBE" | tee -a $R; return 1; }
  echo "mc$1: up with MTP, vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a $R
}
measure() {  # tag moe-cache-MiB spec-args...
  serve $2 "${@:3}" || return
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/q4-mtp2-$1.jsonl --tag $1 --scen chat code edit --runs 3
  echo "$1 (mc$2 ${*:3}): vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a $R
}
sudo systemctl stop qwen4-server
MC=; for mc in 2400 2200 2000 1800 1500 1200; do probe $mc && { MC=$mc; break; }; done
measure live 2700 --spec-type ngram-map-k
if [ -n "$MC" ]; then
  measure ngram-mc$MC $MC --spec-type ngram-map-k
  measure mtp1 $MC "${MTP[@]}" --spec-draft-n-max 1
  measure mtp2 $MC "${MTP[@]}" --spec-draft-n-max 2
  measure mtp3p $MC "${MTP[@]}" --spec-draft-n-max 3 --spec-draft-p-min 0.5
  measure mtp1only $MC --spec-type draft-mtp -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 1
fi
sudo systemctl stop fp-bench
sudo systemctl reset-failed qwen4-server 2>/dev/null
sudo systemd-run --unit qwen4-server --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
  /opt/llama/serve-fp.sh "$M" --moe-cache-mib 2700
for i in $(seq 1 600); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
echo "qwen4-server: $(curl -s localhost:8080/health)" | tee -a $R
echo done | tee -a $R

#!/bin/bash
# Plan 4: Qwen4 with the updated MTP head (Qwen 2026-12-07, unsloth UD-Q4_K_XL shard 00001 sha256 df7f699d...) against
# our old file (c70ce391...) and Inkling-2-Mini, on agent / coding work (not NAR).
# 0. check: the new shard's sha256; gguf_diff.py old vs new (same quant types? which tensors changed?)
# 1. speed (decode.py chat / code / edit, 3 runs, fresh server each): new head, draft-mtp + ngram-map-k at MoE cache
#    1500 (the largest that survives a 16k prompt with MTP), n-max 1 / 2 / 3 (3 with p-min 0.5). B = the setting with
#    the highest chat + code median. Old head and live baseline: run-qwen4-mtp-live.sh (owner: reuse, 2026-12-08).
# 2. quality, the eval of run-qwen4-q3q4-3r.sh (sampled: temperature 0.7, top-p 0.8, top-k 20; fresh server per run):
#    round 1 HumanEval 82 (every second) seed 1; round 2 LiveCodeBench test6 part a seed 2; round 3 part b seed 3;
#    B only (768 / 2048 tokens, thinking off). A = old Qwen4 (ab3-*-q4) and C = Inkling (ink2-he) are the earlier runs.
#    Generated code is tested in the locked-down unit.
# -> runs/abc-*.jsonl, runs/abc.result; qwen4-server is stopped for the run and started again (old file) afterwards.
set -u; cd ~/fp-bench
DIR="<pc>/EVO/AI Staging/Qwen4-35B-A3B"
OLD="$DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
NEW="$DIR/UD-Q4_K_XL-mtp1207/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
HE=~/fp-bench/humaneval-data/HumanEval.jsonl.gz; LCB=~/fp-bench/eval-data/livecodebench/test6.jsonl
R=runs/abc.result; gio trash -f $R
MTP=(--spec-type draft-mtp,ngram-map-k -ctkd q8_0 -ctvd q8_0)
stop() { sudo systemctl stop fp-bench 2>/dev/null; sudo systemctl reset-failed fp-bench 2>/dev/null; sleep 3; }
up() {  # wait for health
  for i in $(seq 1 600); do
    curl -sf localhost:8081/health >/dev/null && return 0
    systemctl is-active -q fp-bench || { echo "$1: DID NOT START" | tee -a $R; return 1; }; sleep 1
  done
  echo "$1: NOT HEALTHY" | tee -a $R; return 1
}
qwen() {  # model moe-cache-MiB spec-args...
  stop
  sudo systemd-run --quiet --unit fp-bench --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
    /opt/llama/llama.cpp/build-fp/bin/llama-server -m "$1" --host 0.0.0.0 --port 8081 -ngl 99 --cpu-moe -c 131072 -np 2 \
    -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 -b 2048 -ub 1024 --cache-ram 2048 \
    --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --moe-cache-cpu-share 0.9 \
    --moe-cache-mib $2 "${@:3}"
  up "$(basename "$(dirname "$1")") mc$2 ${*:3}"
}
speed() {  # tag (server already up)
  python3 -I decode.py --url http://127.0.0.1:8081 --out runs/abc-speed-$1.jsonl --tag $1 --scen chat code edit --runs 3
  python3 -I - "$1" <<'EOF' | tee -a runs/abc.result
import json, statistics as st, sys, collections
d = collections.defaultdict(list)
for l in open(f"runs/abc-speed-{sys.argv[1]}.jsonl"):
    r = json.loads(l); d[r["scen"]].append(r["tok_s"])
m = {k: round(st.median(v), 1) for k, v in d.items()}
print(f"speed {sys.argv[1]}: chat {m.get('chat')} code {m.get('code')} edit {m.get('edit')} score {m.get('chat', 0) + m.get('code', 0):.1f}")
EOF
}
check() {  # tag set problems
  sudo systemd-run --wait --quiet --unit fp-he-check --uid "$USER" --gid "$USER" -p PrivateNetwork=yes -p PrivateTmp=yes \
    -p ProtectSystem=strict -p ProtectHome=read-only -p ReadWritePaths=~/fp-bench/runs -p NoNewPrivileges=yes \
    -p MemoryMax=8G -p MemorySwapMax=0 -p RuntimeMaxSec=2400 -p WorkingDirectory=~/fp-bench \
    /usr/bin/python3 -I he.py check --set $2 --problems $3 --gen runs/$1.jsonl --out runs/$1-verdicts.jsonl --timeout 6
  echo "$1: $(grep -c '"pass"' runs/$1-verdicts.jsonl) / $(wc -l < runs/$1-verdicts.jsonl) pass" | tee -a $R
}
round() {  # who(A|B|C) round set problems seed tokens extra...
  local tag=abc-$2-$1
  gio trash -f runs/$tag.jsonl
  python3 -I he.py gen --url http://127.0.0.1:8081 --problems $4 --out runs/$tag.jsonl --tag $tag --set $3 \
    --temperature 0.7 --seed $5 --max-tokens $6 "${@:7}"
  stop; check $tag $3 $4
}

# 0. check the new shard
sha=$(sha256sum "$NEW" | cut -d' ' -f1); echo "new shard sha256 $sha" | tee -a $R
[ "$sha" = df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6 ] || { echo "WRONG SHA, stop" | tee -a $R; exit 1; }
[ -e "$DIR/UD-Q4_K_XL-mtp1207/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" ] || \
  ln "$DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" "$DIR/UD-Q4_K_XL-mtp1207/"
python3 -I gguf_diff.py "$OLD" "$NEW" | tee runs/abc-gguf-diff.txt | tail -3 | tee -a $R

# 1. speed
sudo systemctl stop qwen4-server
qwen "$NEW" 1500 "${MTP[@]}" --spec-draft-n-max 1 && speed new-mtp1
qwen "$NEW" 1500 "${MTP[@]}" --spec-draft-n-max 2 && speed new-mtp2
qwen "$NEW" 1500 "${MTP[@]}" --spec-draft-n-max 3 --spec-draft-p-min 0.5 && speed new-mtp3p
stop
best=$(grep -E "^speed new-" $R | sort -t' ' -k10 -n | tail -1 | cut -d' ' -f2 | tr -d :)
case $best in
  new-mtp1)  B=(--spec-draft-n-max 1) ;;
  new-mtp2)  B=(--spec-draft-n-max 2) ;;
  *)         B=(--spec-draft-n-max 3 --spec-draft-p-min 0.5) ;;
esac
echo "B = $best (${B[*]})" | tee -a $R

# 2. quality: B only
qwen "$NEW" 1500 "${MTP[@]}" "${B[@]}" && round B r1 humaneval $HE 1 768 --every 2
qwen "$NEW" 1500 "${MTP[@]}" "${B[@]}" && round B r2 lcb $LCB 2 2048 --part a
qwen "$NEW" 1500 "${MTP[@]}" "${B[@]}" && round B r3 lcb $LCB 3 2048 --part b
stop

sudo systemctl reset-failed qwen4-server 2>/dev/null
sudo systemd-run --unit qwen4-server --uid "$USER" --gid "$USER" -p MemoryMax=27917287424 -p MemorySwapMax=0 \
  /opt/llama/serve-fp.sh "$OLD" --moe-cache-mib 2700
for i in $(seq 1 600); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
echo "qwen4-server: $(curl -s localhost:8080/health)" | tee -a $R
echo done | tee -a $R

#!/bin/bash
# Plan 4 part D5: does the fused depth-decoder kernel speak as clearly as the unchanged path? Breeze-TTS-2.cpp-fp's
# breeze-cli writes samples for each config (CONFIGS, default "base attn"; attn = BREEZE_DEPTH_ATTN=1) on the read-aloud app's q8_0
# GGUF: the read-aloud app's five texts x two voices x 3 runs, seed 42 (breeze_timings.py, so timings come with them); then
# breeze_roundtrip.py transcribes them all with dictation as the read-aloud app's tts_roundtrip.py does and gives each config a
# verdict against base (rule in breeze_roundtrip.py). Needs PC-02's GPU (the GPU must be free first). -> runs/speech/<RUN>.jsonl (timings), <RUN>-roundtrip.jsonl, <RUN>.result (RUN=q1)
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}    # the bench folder (owner 2026-12-09: in AI Staging, not the system drive)
set -u; cd "$B" || exit 1
CLI=<pc>/EVO/llama.cpp/speech/Breeze-TTS-2.cpp-fp/build-fp/breeze-cli
GGUF=<pc>/Sabrent/AI/TTS/Breeze-TTS-2/Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf
READALOUD=<pc>/EVO/llama.cpp/speech
PY=<pc>/EVO/venv/readaloud/bin/python
RUN=${RUN:-q1}; CONFIGS=${CONFIGS:-"base attn"}
OUT=runs/speech; R=$OUT/$RUN.result; J=$OUT/$RUN.jsonl; RT=$OUT/$RUN-roundtrip.jsonl; W=$OUT/wav-$RUN
# the tools run from the bench's speech/ folder (copies of research/speech/breeze_timings.py and breeze_roundtrip.py)
for f in "$R" "$J" "$RT" "$W" "$OUT/$RUN-verdict.json" "$OUT/$RUN-roundtrip.err"; do
  [ -e "$f" ] && { echo "$f exists: move it to the Trash first"; exit 1; }
done
mkdir -p "$W"
log() { echo "$*" | tee -a "$R"; }
log "start $(date '+%F %T'), binary $CLI ($(stat -c %y "$CLI" | cut -c1-19)), commit $(git -C "$(dirname "$CLI")/.." rev-parse --short HEAD) + $(git -C "$(dirname "$CLI")/.." status --short --untracked-files=no | wc -l) changed files"
on() { [[ "+$1+" == *"+$2+"* ]] && echo 1 || echo 0; }   # is switch $2 in config $1
for cfg in $CONFIGS; do
  env BREEZE_DEPTH_QKV=$(on "$cfg" qkv) BREEZE_DEPTH_ATTN=$(on "$cfg" attn) \
    timeout 3600 python3 -I speech/breeze_timings.py --cli "$CLI" --gguf "$GGUF" --voices <pc>/Sabrent/AI/TTS/voices \
      --out "$J" --tag "$cfg" --texts en-short zh-short mixed en-long zh-long --runs 3 --wav-dir "$W" > /dev/null 2>&1
  log "$cfg: $(grep -c "\"tag\": \"$cfg\"" "$J") samples, $(grep "\"tag\": \"$cfg\"" "$J" | grep -c '"error"') failed"
done
# shellcheck disable=SC2086  # CONFIGS splits into the expected tags on purpose
timeout 3600 "$PY" -I speech/breeze_roundtrip.py --wav-dir "$W" --readaloud-speech "$READALOUD" --out "$RT" --expect $CONFIGS \
  > "$OUT/$RUN-verdict.json" 2> "$OUT/$RUN-roundtrip.err"
rc=$?
if [ ! -s "$OUT/$RUN-verdict.json" ]; then
  log "round trip FAILED (exit $rc): $(tail -3 "$OUT/$RUN-roundtrip.err" | tr '\n' ' ')"; exit 1
fi
log "round trip: $(wc -l < "$RT") transcribed; verdict: $(tr -d '\n ' < "$OUT/$RUN-verdict.json")"
[ $rc = 0 ] || { log "a config FAILS the quality rule (exit $rc)"; exit 1; }
log "done $(date '+%F %T')"

#!/bin/bash
# Plan 4 part D3: the depth decoder changes of Breeze-TTS-2.cpp-fp (branch fp-speech) against its own default path, in
# one binary. Configs (CONFIGS, default "base qkv attn"): base; qkv = BREEZE_DEPTH_QKV=1 (one q/k/v matvec); attn =
# BREEZE_DEPTH_ATTN=1 (rotation, cache write and attention in one kernel, GGML_OP_DEPTH_ATTN); a + joins switches.
# (fa = BREEZE_DEPTH_FA=1, ggml_flash_attn_ext per layer, ran in RUN=d3 at fork commit 000ac73; later commits dropped it.) breeze_timings.py on the read-aloud app's q8_0 GGUF, voices and texts
# (en-short, en-long), seed 42, 2 runs each, then the wavs of every config against base's (same seed: equal bytes =
# the same audio). Needs PC-02's GPU (the GPU must be free first). -> runs/speech/<RUN>.jsonl, .result (RUN=d3)
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}    # the bench folder (owner 2026-12-09: in AI Staging, not the system drive)
set -u; cd "$B" || exit 1
CLI=<pc>/EVO/llama.cpp/speech/Breeze-TTS-2.cpp-fp/build-fp/breeze-cli
GGUF=<pc>/Sabrent/AI/TTS/Breeze-TTS-2/Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf
RUN=${RUN:-d3}; CONFIGS=${CONFIGS:-"base qkv attn"}
OUT=runs/speech; R=$OUT/$RUN.result; J=$OUT/$RUN.jsonl; W=$OUT/wav-$RUN
for f in "$R" "$J" "$W"; do [ -e "$f" ] && { echo "$f exists: move it to the Trash first"; exit 1; }; done
mkdir -p "$W"
log() { echo "$*" | tee -a "$R"; }
log "start $(date '+%F %T'), binary $CLI ($(stat -c %y "$CLI" | cut -c1-19)), commit $(git -C "$(dirname "$CLI")/.." rev-parse --short HEAD) + $(git -C "$(dirname "$CLI")/.." status --short --untracked-files=no | wc -l) changed files"
on() { [[ "+$1+" == *"+$2+"* ]] && echo 1 || echo 0; }   # is switch $2 in config $1
for cfg in $CONFIGS; do
  env BREEZE_DEPTH_FA=$(on "$cfg" fa) BREEZE_DEPTH_QKV=$(on "$cfg" qkv) BREEZE_DEPTH_ATTN=$(on "$cfg" attn) \
    timeout 1200 python3 -I speech/breeze_timings.py --cli "$CLI" --gguf "$GGUF" --voices <pc>/Sabrent/AI/TTS/voices \
      --out "$J" --tag "$cfg" --texts en-short en-long --runs 2 --wav-dir "$W" > /dev/null 2>&1
  log "$cfg: $(grep -c "\"tag\": \"$cfg\"" "$J") runs, $(grep "\"tag\": \"$cfg\"" "$J" | grep -c '"error"') failed"
done
# the same audio? base against itself (run 0 vs 1) first: the GPU path must be repeatable for the comparison to mean anything
for f in "$W"/base-*-0.wav; do
  name=${f##*/base-}; name=${name%-0.wav}
  line="$name: base run0=run1 $(cmp -s "$f" "$W/base-$name-1.wav" && echo yes || echo NO)"
  for cfg in $CONFIGS; do [ "$cfg" = base ] && continue; line="$line, $cfg=base $(cmp -s "$f" "$W/$cfg-$name-0.wav" && echo yes || echo NO)"; done
  log "$line"
done
log "done $(date '+%F %T')"

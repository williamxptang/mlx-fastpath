#!/bin/bash
# Plan 4 part D5: the KLD gate for the depth-decoder changes (the rule is in depth_kld.py and results.md "D5: the KLD
# gate", fixed before the run). Needs PC-02's GPU (the GPU must be free first).
# 1. a base run of Breeze-TTS-2.cpp-fp's breeze-cli on the read-aloud app's q8_0 GGUF dumps every depth-decoder frame it runs
#    (BREEZE_DEPTH_DUMP): the read-aloud app's five texts x two voices, seed 42, one run each (breeze_timings.py)
# 2. breeze-depth-logits replays those frames teacher forced: f16 base, q8_0 base twice, q8_0 qkv, q8_0 attn
# 3. depth_kld.py: control f16 -> q8_0, noise q8_0 -> q8_0 again, candidates qkv and attn (and f16 -> attn, reported)
# CFG=<scale>: the base run uses breeze-cli --cfg-scale (two rows a frame); unset, breeze-cli's default 1.0 (one row)
# -> runs/speech/<RUN>.result, <RUN>-kld.json (RUN=k1); frames and logits (GBs) stay in runs/speech/<RUN>-data, not in
#    git (their sha256 sums go in the result)
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}    # the bench folder (owner 2026-12-09: in AI Staging, not the system drive)
set -u; cd "$B" || exit 1
BUILD=<pc>/EVO/llama.cpp/speech/Breeze-TTS-2.cpp-fp/build-fp
G=<pc>/Sabrent/AI/TTS/Breeze-TTS-2/Breeze-TTS-2-GGUF
RUN=${RUN:-k1}; CFG=${CFG:-}
OUT=runs/speech; R=$OUT/$RUN.result; K=$OUT/$RUN-kld.json; D=$OUT/$RUN-data
# the tools run from the bench's speech/ folder (copies of research/speech/breeze_timings.py and depth_kld.py)
for f in "$R" "$K" "$D"; do
  [ -e "$f" ] && { echo "$f exists: move it to the Trash first"; exit 1; }
done
mkdir -p "$D"
log() { echo "$*" | tee -a "$R"; }
log "start $(date '+%F %T'), CFG=${CFG:-unset}, build $BUILD, commit $(git -C "$BUILD/.." rev-parse --short HEAD) + $(git -C "$BUILD/.." status --short --untracked-files=no | wc -l) changed files"
BREEZE_DEPTH_DUMP="$D/frames.bin" timeout 3600 python3 -I speech/breeze_timings.py --cli "$BUILD/breeze-cli" \
  --gguf "$G/breeze-tts-2-q8_0.gguf" --voices <pc>/Sabrent/AI/TTS/voices --out "$D/dump.jsonl" --tag dump \
  --texts en-short zh-short mixed en-long zh-long --runs 1 --wav-dir "$D/wav" ${CFG:+--cfg-scale "$CFG"} > /dev/null 2>&1
log "dump: $(wc -l < "$D/dump.jsonl") samples, $(grep -c '"error"' "$D/dump.jsonl") failed, $(stat -c %s "$D/frames.bin") bytes of frames"
[ "$(grep -c '"error"' "$D/dump.jsonl")" = 0 ] || { log "a dump sample failed"; exit 1; }
logits() {   # tag, gguf, BREEZE_DEPTH_QKV, BREEZE_DEPTH_ATTN
  env BREEZE_DEPTH_QKV="$3" BREEZE_DEPTH_ATTN="$4" timeout 1800 "$BUILD/breeze-depth-logits" "$G/$2" "$D/frames.bin" \
    "$D/$1.bin" > "$D/$1.log" 2>&1 || { log "$1 FAILED: $(tail -2 "$D/$1.log" | tr '\n' ' ')"; exit 1; }
  log "$1: $(grep -E '^backend|frames$' "$D/$1.log" | tr '\n' ' ')"
}
logits f16 breeze-tts-2-f16.gguf 0 0
logits q8 breeze-tts-2-q8_0.gguf 0 0
logits q8-again breeze-tts-2-q8_0.gguf 0 0
logits q8-qkv breeze-tts-2-q8_0.gguf 1 0
logits q8-attn breeze-tts-2-q8_0.gguf 0 1
python3 -I speech/depth_kld.py --pair control "$D/f16.bin" "$D/q8.bin" --pair noise "$D/q8.bin" "$D/q8-again.bin" \
  --pair qkv "$D/q8.bin" "$D/q8-qkv.bin" --pair attn "$D/q8.bin" "$D/q8-attn.bin" \
  --pair f16-to-attn "$D/f16.bin" "$D/q8-attn.bin" --control control --noise noise --candidates qkv attn > "$K"
rc=$?
[ -s "$K" ] || { log "depth_kld.py FAILED (exit $rc)"; exit 1; }
log "sha256: $(cd "$D" && sha256sum frames.bin f16.bin q8.bin q8-again.bin q8-qkv.bin q8-attn.bin | cut -c1-16,65- | tr '\n' ' ')"
log "verdicts: $(python3 -I -c 'import json, sys; print({t: v["verdict"] for t, v in json.load(open(sys.argv[1]))["verdicts"].items()})' "$K")"
log "done $(date '+%F %T')"
exit $rc

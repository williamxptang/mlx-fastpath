#!/bin/bash
# Plan 4 part D3: break GGML_OP_DEPTH_ATTN's CUDA kernel one way at a time, rebuild breeze-test-depth in the fork's
# build-fp, run Breeze's depth test on the GPU, restore. Every mutant must fail the test (exit 1: a failed check);
# another exit (a timeout, a crash) is reported as such, not as caught. The unmutated test must pass first.
# The good state is the fork ggml's commit: refuses a changed tree, puts the file back and rebuilds on any exit.
# Needs PC-02's GPU (the GPU must be free first). -> runs/speech/mutate-depth-attn.result
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}    # the bench folder (owner 2026-12-09: in AI Staging, not the system drive)
set -u; cd "$B" || exit 1
FORK=<pc>/EVO/llama.cpp/speech/Breeze-TTS-2.cpp-fp
GG=$FORK/third_party/ggml
F=src/ggml-cuda/depth-attn.cu
R=runs/speech/mutate-depth-attn.result
[ -e "$R" ] && { echo "$R exists: move it to the Trash first"; exit 1; }
mkdir -p runs/speech
git -C "$GG" diff --quiet HEAD -- "$F" || { echo "$GG/$F has uncommitted changes: commit or restore it first"; exit 1; }
export PATH=/usr/local/cuda-13.5/bin:$PATH
build() { (cd "$FORK" && nice -n 10 cmake --build build-fp -j 12 --target breeze-test-depth breeze-cli > /dev/null 2>&1); }
restore() { git -C "$GG" checkout HEAD -- "$F" && touch "$GG/$F"; }
trap 'restore; build' EXIT
test_gpu() { (cd "$FORK" && timeout 900 build-fp/breeze-test-depth --gpu > /dev/null 2>&1); echo $?; }
log() { echo "$*" | tee -a "$R"; }
log "start $(date '+%F %T'), ggml $(git -C "$GG" rev-parse --short HEAD), breeze $(git -C "$FORK" rev-parse --short HEAD)"
build || { log "the unmutated build FAILED"; exit 1; }
rc0=$(test_gpu)
[ "$rc0" = 0 ] || { log "the unmutated test fails (rc=$rc0): the mutants would mean nothing"; exit 1; }
log "unmutated: test rc=0"

mut() {  # name, old, new: old must occur once in the kernel file
  restore
  python3 -I -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert s.count(o)==1,o;open(p,\"w\").write(s.replace(o,n))" \
    "$GG/$F" "$2" "$3" || { log "$1: ANCHOR MISSING"; return; }
  touch "$GG/$F"
  build || { log "$1: BUILD FAILED"; return; }
  local rc; rc=$(test_gpu)
  log "$1: test rc=$rc $(case $rc in (1) echo caught;; (0) echo SURVIVED;; (*) echo "OTHER EXIT (timeout or crash)";; esac)"
}

mut "no cache write" '    if (h % group == 0) {' '    if (false) {'
mut "q at the next position" 'const float q = depth_rope(col + h*hd, d, half, (float) pos, theta_scale, ff);' \
  'const float q = depth_rope(col + h*hd, d, half, (float) (pos + 1), theta_scale, ff);'
mut "this step's v read from the k slot" \
  'v = qkv[(size_t) ((p - start)*rows + b) * stride + (n_head + n_kv_head + g)*hd + d];' \
  'v = qkv[(size_t) ((p - start)*rows + b) * stride + (n_head + g)*hd + d];'
mut "wrong kv group" '    const int g = h / group;' '    const int g = h % n_kv_head;'
mut "own position left out" '    const int n_keys = pos + 1;' '    const int n_keys = pos > 0 ? pos : 1;'
mut "branch ignored" '    const int b = t % rows;' '    const int b = 0;'
mut "frequency factors ignored" '    const float theta = pos * powf(theta_scale, (float) i) / ff[i];' \
  '    const float theta = pos * powf(theta_scale, (float) i);'
mut "no attention scale" '            score[p] = s * scale;' '            score[p] = s;'

restore
build
log "restored: test rc=$(test_gpu); ggml file equals the commit: $(git -C "$GG" diff --quiet HEAD -- "$F" && echo yes || echo NO)"
trap - EXIT

#!/bin/bash
# Plan 4 part D5: break the KLD gate kit (fork src/depth_decoder.cpp: frame dump, teacher forced logits) one way at a
# time, rebuild breeze-test-depth in the fork's build-fp, run Breeze's depth test on the CPU, restore. Every mutant must
# fail the test (exit 1: a failed check); another exit (a timeout, a crash) is reported as such, not as caught. The
# unmutated test must pass first. The good state is the fork's commit: refuses a changed file, puts it back and
# rebuilds on any exit. On the CPU by default; GPU=1 runs the test on the GPU (the GPU must be free first), where the
# fused kernel's path runs too. -> runs/speech/mutate-depth-kld.result (GPU=1: mutate-depth-kld-gpu.result)
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}    # the bench folder (owner 2026-12-09: in AI Staging, not the system drive)
set -u; cd "$B" || exit 1
FORK=<pc>/EVO/llama.cpp/speech/Breeze-TTS-2.cpp-fp
F=src/depth_decoder.cpp
GPU=${GPU:-0}
R=runs/speech/mutate-depth-kld$([ "$GPU" = 1 ] && echo -gpu).result
[ -e "$R" ] && { echo "$R exists: move it to the Trash first"; exit 1; }
mkdir -p runs/speech
git -C "$FORK" diff --quiet HEAD -- "$F" || { echo "$FORK/$F has uncommitted changes: commit or restore it first"; exit 1; }
export PATH=/usr/local/cuda-13.5/bin:$PATH
build() { (cd "$FORK" && nice -n 10 cmake --build build-fp -j 12 --target breeze-test-depth breeze-cli breeze-depth-logits > /dev/null 2>&1); }
restore() { git -C "$FORK" checkout HEAD -- "$F" && touch "$FORK/$F"; }
trap 'restore; build' EXIT
test_cpu() { (cd "$FORK" && timeout 900 nice -n 10 build-fp/breeze-test-depth $([ "$GPU" = 1 ] && echo --gpu) > /dev/null 2>&1); echo $?; }
log() { echo "$*" | tee -a "$R"; }
log "start $(date '+%F %T'), breeze $(git -C "$FORK" rev-parse --short HEAD)"
build || { log "the unmutated build FAILED"; exit 1; }
rc0=$(test_cpu)
[ "$rc0" = 0 ] || { log "the unmutated test fails (rc=$rc0): the mutants would mean nothing"; exit 1; }
log "unmutated: test rc=0"

mut() {  # name, old, new: old must occur once in the file
  restore
  python3 -I -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert s.count(o)==1,o;open(p,\"w\").write(s.replace(o,n))" \
    "$FORK/$F" "$2" "$3" || { log "$1: ANCHOR MISSING"; return; }
  touch "$FORK/$F"
  build || { log "$1: BUILD FAILED"; return; }
  local rc; rc=$(test_cpu)
  log "$(date '+%T') $1: test rc=$rc $(case $rc in (1) echo caught;; (0) echo SURVIVED;; (*) echo "OTHER EXIT (timeout or crash)";; esac)"
}

mut "forced code of the step before" '(size_t) (h * streams + s) * sizeof(int32_t))' \
  '(size_t) ((h > 0 ? h - 1 : 0) * streams + s) * sizeof(int32_t))'
mut "forced code of the first step at every step" '(size_t) (h * streams + s) * sizeof(int32_t))' '(size_t) (s) * sizeof(int32_t))'
mut "steps written out of order" 'logit_cols = logit_cols ? ggml_concat(ctx, logit_cols, l, 1) : l;' \
  'logit_cols = logit_cols ? ggml_concat(ctx, l, logit_cols, 1) : l;'
mut "dump without its codes" '        frame.codes = out;' '        frame.codes = {};'
mut "dump with only the first row's hidden state" '        frame.hidden = hidden;' \
  '        frame.hidden = std::vector<float>(hidden.begin(), hidden.begin() + hs); frame.hidden.resize(hidden.size());'
mut "replay ignores the temperature" \
  '    ggml_backend_tensor_set(f.inv_temp, fr.inv_temp.data(), 0, fr.inv_temp.size() * sizeof(float));
    ggml_backend_tensor_set(f.forced,' '    ggml_backend_tensor_set(f.forced,'
mut "replay ignores the CFG scale" \
  '    if (fr.n_cfg > 0) ggml_backend_tensor_set(f.cfg, fr.cfg.data(), 0, fr.cfg.size() * sizeof(float));' ''
# leaves the forced input out of the graph altogether: expected to make ggml abort on it, not to fail a check
mut "forcing ignored (the drawn code conditions)" '                                         : code;' \
  '                                         : code; cond = code;'

restore
build
log "restored: test rc=$(test_cpu); file equals the commit: $(git -C "$FORK" diff --quiet HEAD -- "$F" && echo yes || echo NO); done $(date '+%F %T')"
trap - EXIT

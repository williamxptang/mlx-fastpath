#!/bin/bash
# Break Patch E (--sleep-mode context, POST /sleep) one way at a time, rebuild build-sleep, run its tests (0.8B),
# restore. Every mutant must fail at least one test. Result lines in runs/ctxsleep/mutate.result.
# Runs on PC-02 with its GPU (the GPU must be free first). It edits the fork's working tree (source/, the
# checkout build-fp is built from too): do not rebuild build-fp while it runs. The good state is the fork's commit:
# the script refuses a tree with changes and puts the committed files back on any exit.
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}
SRC=<pc>/EVO/llama.cpp/source
OUT="$B/runs/ctxsleep"
mkdir -p "$OUT" || exit 1
cd "$SRC" || exit 1
[ "$(git branch --show-current)" = fp-ctxsleep ] || { echo "the fork is not on fp-ctxsleep"; exit 1; }
FILES="common/arg.cpp tools/server/server-context.cpp tools/server/server-queue.cpp tools/server/server-queue.h"
git diff --quiet HEAD -- $FILES || { echo "the fork has uncommitted changes in $FILES: commit or restore them first"; exit 1; }
export PATH=/usr/local/cuda-13.5/bin:$PATH LLAMA_SERVER_BIN_PATH=$SRC/build-sleep/bin/llama-server
export LLAMA_TEST_HYBRID_GGUF=<pc>/Sabrent/AI/LLM/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-UD-Q4_K_XL.gguf
PY=<pc>/EVO/venv/llama-convert/bin/python
R="$OUT/mutate${ONLY:+-only}.result"    # ONLY=<name>: run that mutant alone
[ -e "$R" ] && gio trash -f "$R"

restore() { git checkout HEAD -- $FILES && touch $FILES; }
# on any exit: the committed files back, and the binary rebuilt from them (a mutant must not stay in build-sleep)
trap 'restore; nice -n 10 cmake --build build-sleep -j 12 --target llama-server > "$OUT/mutate-build.log" 2>&1' EXIT
# a server left on the test port would answer in place of the one under test: refuse to run next to one
tests() {
  if ss -ltn | grep -q ':8095 '; then echo "PORT 8095 BUSY: not run"; return; fi
  (cd tools/server/tests && timeout 1800 $PY -m pytest --noconftest -q --tb=no -rf -p no:cacheprovider unit/test_sleep_context.py 2>&1 | grep -E "^FAILED|passed|failed|error")
  pkill -f "^$SRC/build-sleep/bin/llama-server" 2>/dev/null
}

mut() {  # name, file, old, new: the text old must occur once in file
  [ -n "${ONLY:-}" ] && [ "$1" != "$ONLY" ] && return
  restore
  python3 -I -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert s.count(o)==1,o;open(p,\"w\").write(s.replace(o,n))" "$2" "$3" "$4" \
    || { echo "$1: ANCHOR MISSING" >> "$R"; return; }
  nice -n 10 cmake --build build-sleep -j 12 --target llama-server > "$OUT/mutate-build.log" 2>&1 || { echo "$1: BUILD FAILED" >> "$R"; return; }
  { echo "== $1"; tests; } >> "$R"
}

mut "the flag never selects context mode" common/arg.cpp \
  'params.sleep_keep_model = true;' 'params.sleep_keep_model = false;'
mut "sleep keeps the contexts" tools/server/server-context.cpp \
  'llama_init->free_context();' '(void) 0;'
mut "a wake loads the model again" tools/server/server-context.cpp \
  'const bool keep_model = is_resume && params_base.sleep_keep_model && llama_init && llama_init->model();' \
  'const bool keep_model = false;'
mut "the kept prompts are not restored" tools/server/server-context.cpp \
  'slot.prompt = std::move(kept.prompt);' 'slot.prompt_clear();'
mut "the draft state is not restored" tools/server/server-context.cpp \
  'if (ok && !kept.dft.empty()) {' 'if (false) {'
mut "no room check before a wake" tools/server/server-context.cpp \
  'if (ctx_dev_bytes > 0 && free_now < ctx_dev_bytes + margin) {' 'if (false) {'
mut "a failed wake aborts" tools/server/server-context.cpp \
  'if (!wake_contexts()) {
                    return false;' 'if (!wake_contexts()) {
                    GGML_ABORT("wake failed");'
mut "a request ignores a failed wake" tools/server/server-queue.cpp \
  'return false; // the wake gave up' 'return true; // the wake gave up'
mut "/sleep waits out a running request instead of refusing it" tools/server/server-queue.cpp \
  '    if (n_inflight > 0) {
        return SERVER_SLEEP_BUSY; // at once; a request still waking is caught by the loop'"'"'s should_sleep()
    }
    req_sleep_now = true;' '    req_sleep_now = true;'
mut "a smaller wake margin" tools/server/server-context.cpp \
  'const size_t margin = 256ull*1024*1024;' 'const size_t margin = 64ull*1024*1024;'
mut "a refused request stays in flight" tools/server/server-queue.cpp \
  'return false; // the wake gave up' 'n_inflight++; return false; // the wake gave up'
mut "a wake does not retry" tools/server/server-queue.h \
  'wake_timeout_ms = timeout_ms;' 'wake_timeout_ms = 0;'
mut "a wake drops the RAM prompt cache" tools/server/server-context.cpp \
  'if (!(keep_model && prompt_cache)) {' 'if (true) {'
mut "/sleep does not sleep" tools/server/server-queue.cpp \
  '    req_sleep_now = true;
    condition_tasks.notify_all();' '    req_sleep_now = false;
    condition_tasks.notify_all();'

trap - EXIT
restore
nice -n 10 cmake --build build-sleep -j 12 --target llama-server > "$OUT/mutate-build.log" 2>&1
{ echo "== restored"; tests; git diff --quiet HEAD -- $FILES && echo "the tree equals the fork's commit $(git rev-parse --short HEAD)"; } >> "$R"

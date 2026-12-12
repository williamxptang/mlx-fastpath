#!/bin/bash
# Break Patch A + A2 one way at a time, rebuild build-fp, run the new tests (0.8B), restore. Result lines in mutate.result.
cd /opt/llama/llama.cpp; F=tools/server/server-context.cpp; cp $F ~/fp-bench/server-context.cpp.good
export PATH=/usr/local/cuda-13.5/bin:$PATH LLAMA_SERVER_BIN_PATH=/opt/llama/llama.cpp/build-fp/bin/llama-server
export LLAMA_TEST_HYBRID_GGUF=<pc>/Data/AI/LLM/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-UD-Q4_K_XL.gguf
R=~/fp-bench/mutate.result; gio trash -f $R
mut() {  # name, python replace old new
  cp ~/fp-bench/server-context.cpp.good $F
  python3 -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert s.count(o)==1,o;open(p,\"w\").write(s.replace(o,n))" $F "$2" "$3" || { echo "$1: ANCHOR MISSING" >> $R; return; }
  cmake --build build-fp -j 12 --target llama-server > ~/fp-bench/mutate-build.log 2>&1 || { echo "$1: BUILD FAILED" >> $R; return; }
  r=$(cd tools/server/tests && /opt/llama/venv/bin/python -m pytest --noconftest -q --tb=no unit/test_checkpoint_placement.py 2>&1 | tail -1)
  echo "$1: $r" >> $R
}
mut "junction never planned" "slot.n_junction = n_prefix;" "(void) n_prefix;"
mut "no batch break at the junction" "if (do_checkpoint && slot.is_junction_pos(slot.prompt.n_tokens())) {" "if (false) {"
mut "periodic points ignored" "const bool is_periodic_pos = params_base.checkpoint_every > 0" "const bool is_periodic_pos = false"
mut "periodic points break the batch (Patch A)" "if (do_checkpoint && slot.is_junction_pos(slot.prompt.n_tokens())) {" "if (do_checkpoint && (slot.is_junction_pos(slot.prompt.n_tokens()) || (params_base.checkpoint_every > 0 && slot.prompt.n_tokens() % params_base.checkpoint_every == 0))) {"
mut "periodic spacing ignored" "n_tokens_start >= slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_every);" "true);"
cp ~/fp-bench/server-context.cpp.good $F
cmake --build build-fp -j 12 --target llama-server > ~/fp-bench/mutate-build.log 2>&1
r=$(cd tools/server/tests && /opt/llama/venv/bin/python -m pytest --noconftest -q --tb=no unit/test_checkpoint_placement.py 2>&1 | tail -1)
echo "restored: $r" >> $R
git diff --stat >> $R

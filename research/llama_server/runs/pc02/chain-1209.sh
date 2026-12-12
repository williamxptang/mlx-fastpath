#!/bin/bash
# 2026-12-09: clean baseline of lite, then misses through direct I/O to the GPU, then UD-IQ4_XS as lite (diag on)
cd ~/fp-bench
DIAG=1 bash run-qwen4-medium.sh base1 "lock0|none|in" "lock11|~/fp-bench/runs/lock-pairs-11.json|in" > runs/base1.log 2>&1
DIAG=1 LITE=$HOME/fp-bench/qwen4-lite-e.sh bash run-qwen4-medium.sh dio1 "lock0dio|none|in|LLAMA_MOE_CACHE_DIRECT_IO=1" "lock11dio|~/fp-bench/runs/lock-pairs-11.json|in|LLAMA_MOE_CACHE_DIRECT_IO=1" > runs/dio1.log 2>&1
DIAG=1 LITE=$HOME/fp-bench/qwen4-lite-iq4.sh bash run-qwen4-medium.sh iq4a "lock0iq4|none|in" "lock11iq4|~/fp-bench/runs/lock-pairs-iq4xs-11.json|in" > runs/iq4a.log 2>&1
echo "chain done $(date)" > runs/chain-1209.done

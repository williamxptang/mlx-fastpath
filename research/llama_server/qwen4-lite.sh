#!/bin/bash
# qwen4-server mode "lite" (was "medium" until v0.4.29; owner 2026-12-09: "remove the lean, and rename medium to be
# 'lite', lite only off load to the SSD while ram is not enough"; first as medium, owner 2026-12-08: "make the medium
# free RAM about 10~15GB"). With the RAM free every expert stays in RAM (page cache) and the SSD is hardly read; when
# another program needs the RAM the kernel drops the unlocked experts and they are re-read from the SSD as needed,
# while the locked 11 GiB never leave RAM. Experts through the page cache (mmap), 4 slots sharing one 96k KV pool, MTP depth 2 + n-gram drafting, draft
# KV q4_0, draft ubatch 256, MoE cache 2024, and expert_lock.py keeping the 11 GiB of most used experts locked in RAM
# (<pc>/EVO/llama.cpp/server/qwen4-lite-lock.json = runs/pc02/lock-pairs-iq4xs-11.json: 6931 of 10496 (layer, expert) pairs, 97 % of
# the decode uses of the MoE cache trace (recorded on UD-Q4_K_XL; not re-traced on UD-IQ4_XS); expert_lock.py refuses a plan made for another model file). Measured (run-qwen4-medium.sh, medium3 lock11in): 13.0-15.6 GiB RAM available; 1 call 58 tok/s, 2 at once 66,
# 4 at once 58-65 total; 60k prompt while 3 others decode 142 s. When another program takes the free RAM (down to 4 GiB
# available): code 19 / edit 16 tok/s (without the lock 2.2 / 2.2), a 4.3k prompt 101 s (without 226 s). Peak VRAM
# 7809 MiB. Models on the Sabrent NVMe (medium5): under the same pressure code 33 / edit 25 tok/s, 4.3k prompt 56 s.
# Model: UD-IQ4_XS since v0.4.36 (owner 2026-12-09: "Switch to XS, but keep XL in ai folder as backup"; full eval
# run-qwen4-iq4-eval.sh: ties or leads UD-Q4_K_XL on HumanEval, GSM8K and tool calls, trails on hard LiveCodeBench,
# faster). The numbers above were measured on UD-Q4_K_XL, the backup in AI/LLM.
# On UD-IQ4_XS (iq4a, chain-1209): RAM free 1 call 63, 4 at once 79 tok/s, 60k prompt 114 s; under the same pressure
# code 48 / edit 64 tok/s, 4.3k prompt 24 s.
# The 4 slots' conversations together stay under 96k tokens.
# The locker runs in the server's unit (qwen4-mode starts it with LimitMEMLOCK=infinity); stopping the unit unlocks.
# The unit runs at ~98 % of its 26 GiB cap (the locked 11 GiB count against it; the rest of its page cache can be
# reclaimed): a much larger load than measured (more checkpoints, a larger --cache-ram) pushes it toward the cap.
# $QWEN4_LOCK_PAIRS picks another pairs file ("none": no lock, the medium before v0.4.23); what it locked goes to the
# unit's journal ("expert lock: ..."). Switch with qwen4-mode. Extra args are appended (a later scalar flag wins).
# The fork's MoE cache reads its uploads from the SSD with direct I/O (past the page cache) when the mmap'd experts are
# more than 1.2x the memory available at start; locked experts are not "available", so 11 GiB locked turned it on and
# every upload re-read the SSD (613 GiB in 20 min, run medium/medium2). The locked and cached experts are in RAM: off.
export LLAMA_MOE_CACHE_DIRECT_IO=${LLAMA_MOE_CACHE_DIRECT_IO:-0}
M="<pc>/Sabrent/AI/LLM/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PAIRS=${QWEN4_LOCK_PAIRS:-<pc>/EVO/llama.cpp/server/qwen4-lite-lock.json}
if [ "$PAIRS" != none ]; then
  # the locker prints one line once everything is locked (EOF if it fails), then keeps running until the unit stops
  coproc LOCKER { exec python3 -I <pc>/EVO/llama.cpp/server/expert_lock.py lock --gguf "$M" --pairs "$PAIRS"; }
  read -r -t 300 -u "${LOCKER[0]}" LOCKED || { echo "expert_lock.py failed or not ready after 300 s" >&2; exit 1; }
  echo "expert lock: $LOCKED"
fi
exec <pc>/EVO/llama.cpp/source/build-fp/bin/llama-server -m "$M" \
  --host 0.0.0.0 --port 8080 -ngl 99 --cpu-moe -np 4 -fa on --lazy-mode on -ot per_layer_token_embd=CPU --jinja -t 12 \
  -b 2048 -ub 1024 --checkpoint-junction-min 512 --checkpoint-every 2048 -ctk q8_0 -ctv q8_0 --moe-cache-cpu-share 0.9 \
  -kvu -c 98304 --load-mode mmap --cache-ram 1024 -ctxcp 8 --spec-type draft-mtp,ngram-map-k -ctkd q4_0 -ctvd q4_0 \
  --spec-draft-n-max 2 --spec-draft-n-ubatch 256 --moe-cache-mib 2024 "$@"

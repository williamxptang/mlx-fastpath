#!/bin/bash
# Decode speed of the 0.8B with and without MTP drafting (llama-server, greedy, 512 new tokens, 3 prompts).
# The server runs in unit fp-mtp with a memory cap and no swap (the v0.4.2 run started it directly, without a unit).
M=<pc>/Data/AI/LLM/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-UD-Q4_K_XL.gguf
S=/opt/llama/llama.cpp/build/bin/llama-server
for spec in ${SPECS:-none draft-mtp}; do
  sudo systemd-run --quiet --unit fp-mtp --uid "$USER" --gid "$USER" -p MemoryMax=8G -p MemorySwapMax=0 \
    -p StandardOutput=file:~/fp-bench/runs/mtp-$spec.log -p StandardError=file:~/fp-bench/runs/mtp-$spec.log \
    $S -m $M --host 127.0.0.1 --port 8082 -ngl 99 -c 16384 -np 1 -fa on --jinja --spec-type $spec ${EXTRA:-}
  for i in $(seq 1 60); do curl -sf localhost:8082/health >/dev/null && break; sleep 1; done
  for q in "Write a detailed explanation of how a CPU cache works." "Write a Python function that parses a CSV file and computes column averages, with comments." "Tell a long story about a lighthouse keeper."; do
    curl -s localhost:8082/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}],\"max_tokens\":512,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
     | python3 -I -c "import json,sys; t=json.load(sys.stdin)[\"timings\"]; print(\"$spec\", t[\"predicted_n\"], round(t[\"predicted_per_second\"],1), \"t/s\", \"draft\", t.get(\"draft_n\"), \"accepted\", t.get(\"draft_n_accepted\"))"
  done
  sudo systemctl stop fp-mtp; sudo systemctl reset-failed fp-mtp 2>/dev/null
done

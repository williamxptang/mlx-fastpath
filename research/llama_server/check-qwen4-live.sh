#!/bin/bash
# Survival check of the live qwen4-server (:8080) after a mode change: decode, a 61.7k-token prompt, then an edit +
# code decode, twice; every request must get a full answer, the server must stay up and swap must not grow. -> runs/live-check.result, runs/live-check.jsonl
# usage: check-qwen4-live.sh <tag>
B=${FP_BENCH:-"<pc>/Sabrent/AI Staging/fp-bench"}    # the bench folder (owner 2026-12-09: in AI Staging, not the system drive)
set -u; cd "$B" || exit 1; U=http://127.0.0.1:8080; R=runs/live-check.result; P=runs/live-check.jsonl; T=$1
swap_used() { free -m | awk '/^Swap:/ {print $3}'; }
log() { echo "$*" | tee -a $R; }
S0=$(swap_used); log "$T: start $(date '+%F %T'), $(<pc>/EVO/llama.cpp/server/qwen4-mode status | tr '\n' ' ')"
for round in 1 2; do
  n0=$(cat $P 2>/dev/null | wc -l)
  python3 -I decode.py --url $U --out $P --tag $T-$round-a --scen code --runs 1 >/dev/null 2>&1
  python3 -I client.py --url $U --out $P --tag $T-$round --scen doc60k --rounds 1 --corpus "corpus/**/*.md" --nar-calls nar-calls >/dev/null 2>&1
  python3 -I decode.py --url $U --out $P --tag $T-$round-b --scen edit code --runs 1 >/dev/null 2>&1
  sleep 2
  curl -sf $U/health >/dev/null || { log "$T: DIED in round $round"; exit 1; }
  [ $(( $(swap_used) - S0 )) -gt 64 ] && { log "$T: swap grew to $(swap_used) MiB"; exit 1; }
  sum=$(python3 -I -c "
import json,sys
r=[json.loads(l) for l in open(sys.argv[1]).readlines()[int(sys.argv[3]):]]   # this round's rows only
d=[x for x in r if x['tag']==sys.argv[2]]; b=[x for x in r if x['tag']==sys.argv[2]+'-b']
print('doc60k', d[-1].get('prompt_n') if d else None, 'tokens', d[-1].get('seconds') if d else None, 's; after it',
      ', '.join(f\"{x['scen']} {x.get('tok_s') or 0:.1f} tok/s\" for x in b))
sys.exit(0 if d and (d[-1].get('prompt_n') or 0) > 60000 and len(b) == 2 and all(x.get('tok_s') for x in b) else 1)
" $P $T-$round $n0) || { log "$T: round $round FAILED: a request got no full answer ($sum)"; exit 1; }
  log "$T: round $round SURVIVED: $sum, $(<pc>/EVO/llama.cpp/server/qwen4-mode status | tail -3 | tr '\n' ' ')"
done
log "$T: PASSED $(date '+%F %T')"

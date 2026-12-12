"""Pin decode.py's scenarios to a server slot: slotprobe.py URL TAG SCEN:SLOT[:MAXTOK] [...] (MAXTOK default 512)
Prints tok/s, tokens per target step and the draft counts for each request, in order."""
import json
import sys
import urllib.request

sys.path.insert(0, ".")
import decode  # noqa: E402

base, tag = sys.argv[1].rstrip("/"), sys.argv[2]
with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
    model = json.load(r)["data"][0]["id"]
for step in sys.argv[3:]:
    name, slot, *mt = step.split(":")
    body = {"model": model, "messages": decode.messages(name), "max_tokens": int(mt[0]) if mt else 512, "temperature": 0.0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}, "id_slot": int(slot)}
    res, secs = decode.call(base, body)
    rec = decode.row(tag, name, 0, res, secs)
    p, a = rec["predicted_n"], rec["accepted"] or 0
    print(f"{tag} {name}@slot{slot}: prompt_n {rec['prompt_n']} {rec['tok_s']:.1f} tok/s, {p / max(p - a, 1):.2f} tok/step, "
          f"draft {rec['draft_n']} acc {a} sha {rec['text_sha']}", flush=True)

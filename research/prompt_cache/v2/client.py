"""Same-prompt client for every server (OpenAI /v1/chat/completions, streamed).
Prompts follow research/kmic68/exp/tps20.py: short question, or the first N corpus tokens + a summarize ask.
Each round adds a unique first line so the cold request never hits a prefix cache; the repeat request
sends the identical body again (measures prefix-cache TTFT)."""
import argparse, glob, json, sys, time, urllib.request
sys.path.insert(0, "<staging>/plan3-m5/v2")
import scen
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--gen", type=int, default=32)
a = ap.parse_args()

TOKDIR = "<staging>/plan3-m5/models/Qwen3.5-2B-oQ4e-mtp"
tok = AutoTokenizer.from_pretrained(TOKDIR)
docs = sorted(glob.glob("<staging>/Kmic-68/research/261118-transferable-ideas/**/*.md", recursive=True))
corpus = tok.encode("\n\n".join(open(p).read() for p in docs) * 3, add_special_tokens=False)
ASK = "\n\nSummarize the document above as a numbered list of its key findings, with numbers."
SHORT = "Explain, step by step, how a CPU cache works and why cache lines matter for performance."


def body(n, r):
    head = f"[benchmark run {r}]\n"
    return head + (SHORT if n == 0 else tok.decode(corpus[:n]) + ASK)


def call(msgs):
    if isinstance(msgs, str):
        msgs = [{"role": "user", "content": msgs}]
    req = {"model": a.model, "messages": msgs, "max_tokens": a.gen,
           "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
           "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); t_first = t_last = None; chunks = 0; usage = None; out = []
    with urllib.request.urlopen(r, timeout=900) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                if piece:
                    now = time.perf_counter(); t_first = t_first or now; t_last = now; chunks += 1; out.append(piece)
    text_out = "".join(out)
    ctoks = (usage or {}).get("completion_tokens") or len(tok.encode(text_out, add_special_tokens=False))
    ptoks = (usage or {}).get("prompt_tokens")
    ttft = t_first - t0
    dec = (ctoks - 1) / (t_last - t_first) if ctoks > 1 and t_last > t_first else None
    return dict(ttft_s=round(ttft, 3), prompt_tokens=ptoks, completion_tokens=ctoks, chunks=chunks,
                decode_tok_s=round(dec, 2) if dec else None,
                prefill_tok_s=round(ptoks / ttft, 1) if ptoks else None, text=text_out)


warm = call(f"[warm-up {a.tag}] Say hello in one sentence.")  # loads the model; not recorded
print(f"{a.tag} warm-up: ttft {warm['ttft_s']}s", flush=True)
corpus = scen.corpus_ids(tok)
with open(a.out, "a") as f:
    for r in range(a.rounds):
        for sc in scen.SCENARIOS:
            res = call(scen.messages(tok, corpus, sc, r))
            f.write(json.dumps(dict(tag=a.tag, round=r, scen=sc, **res)) + "\n"); f.flush()
            print(f"{a.tag} r{r} {sc}: ttft {res['ttft_s']}s prompt {res['prompt_tokens']} decode {res['decode_tok_s']}", flush=True)

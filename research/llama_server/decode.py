"""Decode benchmark client for llama.cpp's llama-server (fastpath Plan 4, step B0).

Fixed prompts, greedy, up to 512 new tokens, non-streamed /v1/chat/completions; one JSONL row per call with the
server's decode speed (`timings.predicted_per_second`), the drafted and accepted token counts (`draft_n`,
`draft_n_accepted`, present only when the server drafted) and a fingerprint of the answer text: greedy drafting is
lossless, so every drafting setting must give the fingerprint of `--spec-type none`.

Scenarios: chat (free text), code (write a module), edit (copy client.py back with 3 changes: the copy-heavy
OpenCode case), narrate (the newest NAR narrator prompt, in the bridge's shape).

usage: python -I decode.py --url http://localhost:8081 --out runs/dec.jsonl --tag mtp2 [--scen chat edit] [--runs 3]
           [--gen 512] [--nar-calls calls/]
Nothing but the Python standard library; runs from any folder (it imports scen.py beside it)."""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scen  # noqa: E402

SCENARIOS = ["chat", "code", "edit", "narrate"]
EDIT_SOURCE = os.path.join(HERE, "client.py")
# (text in the file, its replacement, how the prompt asks for it); the replacement is for checking answers by hand
EDIT_CHANGES = [
    ("def post(url, body):", "def json_request(url, body):",
     "rename the function `post` to `json_request`, at its definition and at every call"),
    ('ap.add_argument("--rounds", type=int, default=5)', 'ap.add_argument("--rounds", type=int, default=3)',
     "change the default of --rounds from 5 to 3"),
    ("def call(base, body, timeout=1800):", "def call(base, body, timeout=900):",
     "change the default timeout of call() from 1800 to 900 seconds"),
]
CHAT = "Explain, step by step, how a CPU cache works and why cache lines matter for performance."
CODE = ("Write a Python module that parses ISO 8601 durations such as P3Y6M4DT12H30M5S or PT0.5S into seconds "
        "(a year is 365 days, a month 30 days). Give it type hints, docstrings, clear errors for bad input, and "
        "pytest tests. Output only the code.")


def messages(name, edit_source=EDIT_SOURCE, calls_dir=scen.NAR_CALLS):
    if name == "chat":
        return [{"role": "user", "content": CHAT}]
    if name == "code":
        return [{"role": "user", "content": CODE}]
    if name == "edit":
        asks = "; ".join(say for _old, _new, say in EDIT_CHANGES)
        src = open(edit_source).read()
        return [{"role": "user", "content": f"Here is a Python file:\n\n```python\n{src}```\n\nReturn the complete "
                                            f"file, unchanged except: {asks}. Output only the code."}]
    if name == "narrate":
        return [{"role": "system", "content": scen.NAR_SYSTEM},
                {"role": "user", "content": open(scen.nar_prompts(calls_dir)[-1]).read()}]
    raise ValueError(name)


def row(tag, name, run, res, seconds):
    tm = res.get("timings") or {}
    choice = res["choices"][0]
    text = choice["message"].get("content") or ""
    draft_n, accepted = tm.get("draft_n"), tm.get("draft_n_accepted")
    return {"tag": tag, "scen": name, "run": run, "prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
            "tok_s": tm.get("predicted_per_second"), "predicted_ms": tm.get("predicted_ms"),
            "draft_n": draft_n, "accepted": accepted, "accept": round(accepted / draft_n, 4) if draft_n else None,
            "finish": choice.get("finish_reason"), "seconds": round(seconds, 3),
            "text_sha": hashlib.sha256(text.encode()).hexdigest()[:16], "text": text}


def call(base, body, timeout=1800):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.load(r)
    return res, time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--scen", nargs="+", default=SCENARIOS, choices=SCENARIOS)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--kwargs", default='{"enable_thinking": false}', help="chat_template_kwargs, JSON")
    ap.add_argument("--edit-source", default=EDIT_SOURCE)
    ap.add_argument("--nar-calls", default=scen.NAR_CALLS, help="folder of NAR's *-gm-prompt.txt files")
    a = ap.parse_args(argv)
    base = a.url.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
        model = json.load(r)["data"][0]["id"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as f:
        for name in a.scen:
            msgs = messages(name, a.edit_source, a.nar_calls)
            for run in range(a.runs):
                body = {"model": model, "messages": msgs, "max_tokens": a.gen, "temperature": 0.0, "stream": False,
                        "chat_template_kwargs": json.loads(a.kwargs)}
                res, secs = call(base, body)
                rec = row(a.tag, name, run, res, secs)
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(f"{a.tag} {name} r{run}: {rec['predicted_n']} tok {rec['tok_s']:.1f} tok/s accept {rec['accept']} "
                      f"sha {rec['text_sha']}", flush=True)


if __name__ == "__main__":
    main()

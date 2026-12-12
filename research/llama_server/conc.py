"""Concurrent decode load for llama-server: k requests at once, one per slot, to see what more slots buy.

usage: python3 -I conc.py --url http://127.0.0.1:8081 --out runs/c.jsonl --tag fast-np4 --k 1 2 4 [--reps 2] [--gen 512]
Request i of a batch uses decode.py's scenario ["code", "edit", "chat"][i % 3] (greedy, thinking off). One JSONL row per
request (decode.row plus k, rep, i) and one summary row per batch: wall seconds, total tokens / wall (aggregate tok/s),
median and lowest per-request tok/s, errors. Standard library only."""
import argparse
import json
import os
import statistics as st
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode  # noqa: E402

SCENS = ["code", "edit", "chat"]


def summarize(rows, wall, errors=0):
    """Batch summary: aggregate = all generated tokens over the batch's wall time (prompts included)."""
    toks = [r["tok_s"] for r in rows if r.get("tok_s")]
    return {"n": len(rows), "errors": errors, "wall": round(wall, 2),
            "agg_tok_s": round(sum(r.get("predicted_n") or 0 for r in rows) / wall, 1) if wall > 0 else None,
            "med_tok_s": round(st.median(toks), 1) if toks else None, "min_tok_s": round(min(toks), 1) if toks else None}


def batch(base, model, k, gen):
    rows, errs = [None] * k, []

    def one(i):
        name = SCENS[i % len(SCENS)]
        body = {"model": model, "messages": decode.messages(name), "max_tokens": gen, "temperature": 0.0,
                "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        try:
            res, secs = decode.call(base, body)
            rows[i] = dict(decode.row("", name, 0, res, secs), i=i)   # i: which request, kept when others fail
        except Exception as e:  # a failed request is counted, the batch goes on
            errs.append(f"{name}: {e}")
    ts = [threading.Thread(target=one, args=(i,)) for i in range(k)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return [r for r in rows if r], time.perf_counter() - t0, errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, nargs="+", required=True); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--gen", type=int, default=512)
    a = ap.parse_args(argv)
    base = a.url.rstrip("/")
    import urllib.request
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
        model = json.load(r)["data"][0]["id"]
    with open(a.out, "a") as f:
        for k in a.k:
            for rep in range(a.reps):
                rows, wall, errs = batch(base, model, k, a.gen)
                for r in rows:
                    f.write(json.dumps(dict(r, tag=a.tag, k=k, rep=rep)) + "\n")
                s = dict(summarize(rows, wall, len(errs)), tag=a.tag, k=k, rep=rep, summary=True, error_text=errs[:3])
                f.write(json.dumps(s) + "\n"); f.flush()
                print(f"{a.tag} k={k} rep={rep}: agg {s['agg_tok_s']} tok/s, per request median {s['med_tok_s']} "
                      f"min {s['min_tok_s']}, wall {s['wall']} s, errors {len(errs)}", flush=True)


if __name__ == "__main__":
    main()

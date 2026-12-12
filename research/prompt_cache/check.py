"""Real-model check of PromptCache (Qwen3.5-2B-OptiQ-4bit on a second Mac, or the 9B on the M5).

For each prompt size: plain fp.generate (no cache), then with a PromptCache: first call, exact repeat, follow-up turn
(prompt + answer + new question), and a new conversation with the same system turn. Records TTFT (prefill seconds),
tokens taken from the cache, and whether the greedy text matches the no-cache run. Every run inside MemoryGuard.

    python research/prompt_cache/check.py --model PATH --out results.jsonl [--sizes 0,4000,16000] [--depth 2]
"""
import argparse
import glob
import json
import time

import mlx_fastpath as fp

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sizes", default="0,4000,16000")
ap.add_argument("--gen", type=int, default=96)
ap.add_argument("--depth", type=int, default=2)
ap.add_argument("--memory-limit-gb", type=float, default=4)
ap.add_argument("--cap-gb", type=float, default=6)
ap.add_argument("--min-free-gb", type=float, default=6)
ap.add_argument("--cache-gb", type=float, default=1.5)
ap.add_argument("--corpus", default="<staging>/Kmic-68/research/261118-transferable-ideas")
a = ap.parse_args()

with fp.MemoryGuard(min_free_gb=a.min_free_gb, max_footprint_gb=a.cap_gb) as guard:
    eng = fp.load(a.model, memory_limit_gb=a.memory_limit_gb, n2=False)
    print("applied:", fp.apply(), flush=True)
    tok = eng.tokenizer
    docs = sorted(glob.glob(a.corpus + "/**/*.md", recursive=True))
    corpus = tok.encode("\n\n".join(open(p).read() for p in docs) * 3, add_special_tokens=False)
    SYSTEM = ("You are a careful assistant for an engineering team. Answer in plain English. Use numbers where the "
              "text gives them and say where each number comes from. Prefer short numbered lists over long paragraphs. "
              "If the text does not say something, write that it does not say it instead of guessing. Keep units, "
              "names and version strings exactly as written. Do not add advice the question did not ask for. "
              "When two parts of the text disagree, name both and say which one is newer.")

    def ids_for(messages):
        return tok.encode(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False), add_special_tokens=False)

    def user(n, ask):
        return (tok.decode(corpus[:n]) + "\n\n" if n else "") + ask

    def run(ids, pc=None):
        st = fp.generate(eng, ids, max_tokens=a.gen, depth=a.depth, cache=pc)
        return dict(prompt_tokens=len(ids), ttft_s=round(st.prefill_time_s, 3),
                    cached=getattr(st, "cached_tokens", 0), decode_tok_s=round(st.decode_tok_s, 1),
                    accept=round(st.acceptance_rate, 3), text=st.text)

    def split_margin(prompt_ids, ref_text, got_text):
        """Where two greedy answers part: the logit of the uncached run's token minus the cached run's token, both read
        from one fresh uncached forward over prompt + the shared start. Small = a near-tie."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        a, b = tok.encode(ref_text, add_special_tokens=False), tok.encode(got_text, add_special_tokens=False)
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if k is None:
            return None
        _, logits = eng._prefill_chunked(list(prompt_ids) + a[:k], make_prompt_cache(eng._model))
        row = logits[0, -1].astype(mx.float32)
        top2 = mx.sort(row)[-2:].tolist()
        return dict(split_at_token=k, margin=round(row[a[k]].item() - row[b[k]].item(), 4),
                    uncached_top2_gap=round(top2[1] - top2[0], 4), uncached_argmax_is_ref=int(mx.argmax(row).item()) == a[k])

    run(ids_for([{"role": "user", "content": "Say hello."}]))                        # warm-up
    rows = []
    for n in [int(x) for x in a.sizes.split(",")]:
        ask1 = user(n, "Summarize the text above as a numbered list of its key findings.")
        conv = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ask1}]
        ids = ids_for(conv)
        pc = fp.PromptCache(max_bytes=int(a.cache_gb * 2**30))
        plain = run(ids)
        first = run(ids, pc)
        repeat = run(ids, pc)
        follow_msgs = conv + [{"role": "assistant", "content": plain["text"]},
                              {"role": "user", "content": "Which of those findings has the largest number?"}]
        follow_ids = ids_for(follow_msgs)
        follow = run(follow_ids, pc)
        follow_plain = run(follow_ids)
        other_ids = ids_for([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Name three uses of a cache."}])
        other = run(other_ids, pc)
        other_plain = run(other_ids)
        for kind, r, ref, p_ids in (("plain", plain, plain, ids), ("first", first, plain, ids), ("repeat", repeat, plain, ids),
                                    ("follow_up", follow, follow_plain, follow_ids),
                                    ("new_conversation", other, other_plain, other_ids)):
            row = dict(split=split_margin(p_ids, ref["text"], r["text"]) if r["text"] != ref["text"] else None,size=n, kind=kind, same_text_as_plain=r["text"] == ref["text"],
                       same_text_as_first=r["text"] == first["text"] if kind == "repeat" else None,
                       plain_ttft_s=ref["ttft_s"], cache_bytes=pc.nbytes, entries=len(pc),
                       **{k: v for k, v in r.items() if k != "text"}, text_head=r["text"][:80])
            rows.append(row)
            print(json.dumps(row), flush=True)
        ng_pc = fp.PromptCache(max_bytes=int(a.cache_gb * 2**30))
        ng_plain = fp.generate_ngram(eng, ids, max_tokens=a.gen)
        for kind in ("ngram_first", "ngram_repeat"):
            t0 = time.perf_counter()
            got = fp.generate_ngram(eng, ids, max_tokens=a.gen, cache=ng_pc)
            row = dict(size=n, kind=kind, same_text_as_plain=got == ng_plain, cached=ng_pc.last["reused"],
                       prompt_tokens=len(ids), wall_s=round(time.perf_counter() - t0, 3), cache_bytes=ng_pc.nbytes,
                       split=None if got == ng_plain else split_margin(ids, tok.decode(ng_plain), tok.decode(got)))
            rows.append(row)
            print(json.dumps(row), flush=True)
        del ng_pc
    rep = guard.report()
    print("guard:", rep, flush=True)
    with open(a.out, "a") as f:
        for row in rows:
            f.write(json.dumps(row | {"peak_footprint_gb": rep["peak_footprint_gb"], "time": time.time()}) + "\n")

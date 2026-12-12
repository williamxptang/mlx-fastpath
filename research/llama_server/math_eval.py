"""GSM8K maths eval for llama-server (grade-school word problems, numeric answers).

usage: python3 -I math_eval.py --url http://127.0.0.1:8080 --problems gsm8k-test.jsonl --out runs/m.jsonl --tag x
           [--every 26] [--max-tokens 768] [--temperature 0] [--seed 1]
Rows of the problems file: {"task_id", "question", "answer"} with the gold number after "####". The model answers in
free text and ends with "Answer: <number>"; the grade is the number after the last "Answer:" (else the last number
in the text) compared with the gold number. One JSONL row per problem: text, extracted, gold, ok, tokens, tok/s."""
import argparse
import json
import re
import time
import urllib.request

ASK = ("Solve this problem. Think step by step, then give the final answer on its own last line as "
       "\"Answer: <number>\".\n\n{question}")
NUM = r"-?\d[\d,]*(?:\.\d+)?"


def norm(s):
    """'1,234.50' -> '1234.5'; None stays None."""
    if s is None:
        return None
    s = s.replace(",", "").strip()
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def gold(answer):
    return norm(answer.split("####")[-1].strip().replace("$", ""))


def extract(text):
    tail = re.findall(r"Answer:\s*\**\s*\$?\s*(" + NUM + ")", text)
    if tail:
        return norm(tail[-1])
    nums = re.findall(NUM, text)
    return norm(nums[-1]) if nums else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--problems", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--every", type=int, default=26); ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(a.problems)][::a.every]
    ok = 0
    with open(a.out, "a") as f:
        for p in rows:
            body = {"messages": [{"role": "user", "content": ASK.format(question=p["question"])}],
                    "max_tokens": a.max_tokens, "temperature": a.temperature, "seed": a.seed, "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False}}
            req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=900) as r:
                res = json.load(r)
            text = res["choices"][0]["message"].get("content") or ""
            tm = res.get("timings") or {}
            got, want = extract(text), gold(p["answer"])
            ok += got == want
            f.write(json.dumps({"tag": a.tag, "task_id": p["task_id"], "verdict": "pass" if got == want else "fail",
                                "extracted": got, "gold": want, "predicted_n": tm.get("predicted_n"),
                                "tok_s": tm.get("predicted_per_second"), "draft_n": tm.get("draft_n"),
                                "accepted": tm.get("draft_n_accepted"), "seconds": round(time.perf_counter() - t0, 3),
                                "text": text}) + "\n")
            f.flush()
    print(f"{a.tag}: {ok} / {len(rows)}")


if __name__ == "__main__":
    main()

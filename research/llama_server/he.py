"""HumanEval and LiveCodeBench for llama-server: quality and speed of one server setup on coding (fastpath Plan 4).

gen:   asks the server for each problem's function (chat, greedy, thinking off) and writes one JSONL row per problem
       with the extracted code and the server's timings (decode tok/s, prompt ms).
check: runs each problem's unit tests against the extracted code, one fresh `python3 -I` per problem with a timeout;
       meant to run inside a locked-down unit (no network, read-only system). Verdicts: pass / fail / timeout.

LiveCodeBench (--set lcb, test6.jsonl): medium + hard problems in two disjoint parts a / b (40 hard + 10 medium each);
a problem passes when every public and hidden test passes (stdin programs for AtCoder, a Solution class with JSON
arguments for LeetCode). Hidden tests are base64 + zlib + pickle; they are unpickled with a loader that refuses
every global (plain data only), in `check`, which runs in the sandbox.

usage: python3 -I he.py gen --url http://127.0.0.1:8081 --problems HumanEval.jsonl.gz --out runs/he-x.jsonl --tag x [--every 2]
           [--set lcb --part a] [--temperature 0.7 --seed 1] [--kwargs '{"reasoning_effort": "none"}']
       python3 -I he.py check --problems HumanEval.jsonl.gz --gen runs/he-x.jsonl --out runs/he-x-verdicts.jsonl [--set lcb]
Nothing but the Python standard library."""
import argparse
import base64
import gzip
import io
import pickle
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

ASK = ("Complete this Python function. Reply with the whole function, including any imports it needs, in one "
       "```python code block and nothing else.\n\n```python\n{prompt}```")
LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
              "generate a correct Python program that matches the specification and passes all tests.")
LCB_STDIN = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test "
             "on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program "
             "runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```")
LCB_FUNC = ("### Format: You will use the following starter code to write the solution to the problem and enclose your "
            "code within delimiters.\n```python\n{starter}\n```")
IMPORTS = ("from typing import *\nfrom collections import *\nfrom heapq import *\nfrom math import *\n"
           "from functools import *\nfrom itertools import *\nfrom bisect import *\nimport collections, heapq, math, "
           "functools, itertools, bisect, string, re, sys\nsys.setrecursionlimit(1 << 20)\n")
FENCE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.S)


def load_problems(path, every=1):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[::every]


def load_lcb(path, part):
    """Medium + hard problems, sorted by id; part a / b = alternate halves: 40 hard + 10 medium each."""
    rows = sorted((json.loads(line) for line in open(path) if line.strip()), key=lambda r: r["question_id"])
    i = "ab".index(part)
    hard = [r for r in rows if r["difficulty"] == "hard"][i::2][:40]
    medium = [r for r in rows if r["difficulty"] == "medium"][i::2][:10]
    return hard + medium


def lcb_messages(row):
    fmt = LCB_FUNC.format(starter=row["starter_code"]) if row["starter_code"].strip() else LCB_STDIN
    return [{"role": "system", "content": LCB_SYSTEM},
            {"role": "user", "content": f"### Question:\n{row['question_content']}\n\n{fmt}\n\n"
                                        "### Answer: (use the provided format with backticks)\n\n"}]


class _PlainData(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def decode_private(text):
    """LiveCodeBench hidden tests: base64 -> zlib -> pickle (of a JSON string); globals refused."""
    obj = _PlainData(io.BytesIO(zlib.decompress(base64.b64decode(text)))).load()
    return json.loads(obj) if isinstance(obj, (str, bytes)) else obj


def lcb_problem(row):
    tests = json.loads(row["public_test_cases"]) + decode_private(row["private_test_cases"])
    meta = json.loads(row["metadata"] or "{}")
    kind = "functional" if tests and tests[0].get("testtype") == "functional" else "stdin"
    return {"task_id": row["question_id"], "kind": kind, "func_name": meta.get("func_name"), "tests": tests}


def _num(t):
    try:
        return float(t)
    except ValueError:
        return None


def same_output(got, want):
    a, b = got.split(), want.split()
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        fx, fy = _num(x), _num(y)
        if fx is None or fy is None or abs(fx - fy) > 1e-6 * max(1.0, abs(fy)):
            return False
    return True


HARNESS = """import json, sys
sys.setrecursionlimit(1 << 20)
exec(open(sys.argv[1]).read(), globals())
args = [json.loads(line) for line in sys.stdin.read().split("\\n") if line.strip()]
print(json.dumps(getattr(Solution(), sys.argv[2])(*args)))
"""


def run_lcb(problem, code, timeout=6, workdir=None):
    """pass only if every test passes; stops at the first failure."""
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        prog = os.path.join(d, "prog.py")
        with open(prog, "w") as f:
            f.write(IMPORTS + code)
        if problem["kind"] == "functional":
            harness = os.path.join(d, "harness.py")
            with open(harness, "w") as f:
                f.write(HARNESS)
            argv = [sys.executable, "-I", harness, prog, problem["func_name"]]
        else:
            argv = [sys.executable, "-I", prog]
        for t in problem["tests"]:
            try:
                r = subprocess.run(argv, input=t["input"], cwd=d, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return "timeout"
            if r.returncode != 0:
                return "fail"
            if problem["kind"] == "functional":
                try:
                    ok = json.loads(r.stdout.strip().splitlines()[-1]) == json.loads(t["output"])
                except (ValueError, IndexError):
                    ok = False
            else:
                ok = same_output(r.stdout, t["output"])
            if not ok:
                return "fail"
    return "pass"


def request_body(content_or_messages, model, max_tokens, temperature=0.0, seed=None, kwargs=None):
    msgs = (content_or_messages if isinstance(content_or_messages, list)
            else [{"role": "user", "content": content_or_messages}])
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": temperature, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False} if kwargs is None else kwargs}
    if temperature > 0:
        body.update(top_p=0.8, top_k=20)
    if seed is not None:
        body["seed"] = seed
    return body


def extract_code(text):
    blocks = FENCE.findall(text)
    return blocks[-1] if blocks else text


def run_tests(problem, code, timeout=10, workdir=None):
    program = (problem["prompt"] + "\n" + code + "\n\n" + problem["test"] + f"\ncheck({problem['entry_point']})\n")
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "timeout"
    return "pass" if r.returncode == 0 else "fail"


def gen(a):
    base = a.url.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
        model = json.load(r)["data"][0]["id"]
    if a.set == "lcb":
        items = [(r["question_id"], lcb_messages(r)) for r in load_lcb(a.problems, a.part)]
    else:
        items = [(p["task_id"], ASK.format(prompt=p["prompt"])) for p in load_problems(a.problems, a.every)]
    with open(a.out, "a") as out:
        for task_id, ask in items:
            body = request_body(ask, model, a.max_tokens, a.temperature, a.seed, json.loads(a.kwargs))
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=1800) as r:
                res = json.load(r)
            secs = time.perf_counter() - t0
            text = res["choices"][0]["message"].get("content") or ""
            tm = res.get("timings") or {}
            rec = {"tag": a.tag, "task_id": task_id, "code": extract_code(text), "text": text,
                   "predicted_n": tm.get("predicted_n"), "tok_s": tm.get("predicted_per_second"),
                   "prompt_ms": tm.get("prompt_ms"), "draft_n": tm.get("draft_n"),
                   "accepted": tm.get("draft_n_accepted"), "seconds": round(secs, 3)}
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(f"{a.tag} {task_id}: {rec['predicted_n']} tok {rec['tok_s']:.1f} tok/s {secs:.1f}s", flush=True)


def check(a):
    rows = [json.loads(line) for line in open(a.gen)]
    if a.set == "lcb":
        wanted = {r["task_id"] for r in rows}
        problems = {r["question_id"]: lcb_problem(r) for r in (json.loads(x) for x in open(a.problems) if x.strip())
                    if r["question_id"] in wanted}
        verdict = lambda r: run_lcb(problems[r["task_id"]], r["code"], timeout=a.timeout)
    else:
        problems = {p["task_id"]: p for p in load_problems(a.problems)}
        verdict = lambda r: run_tests(problems[r["task_id"]], r["code"], timeout=a.timeout)
    with ThreadPoolExecutor(a.workers) as ex:
        verdicts = list(ex.map(verdict, rows))
    with open(a.out, "w") as out:
        for r, v in zip(rows, verdicts):
            out.write(json.dumps({"tag": r["tag"], "task_id": r["task_id"], "verdict": v}) + "\n")
    n = sum(1 for line in open(a.out) if json.loads(line)["verdict"] == "pass")
    print(f"{a.gen}: {n}/{len(rows)} pass")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("--url", required=True); g.add_argument("--problems", required=True)
    g.add_argument("--out", required=True); g.add_argument("--tag", required=True)
    g.add_argument("--every", type=int, default=1, help="every Nth problem (2 = 82 of 164)")
    g.add_argument("--max-tokens", type=int, default=768)
    g.add_argument("--set", choices=["humaneval", "lcb"], default="humaneval")
    g.add_argument("--part", choices=["a", "b"], default="a", help="lcb: which half")
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--kwargs", default='{"enable_thinking": false}', help="chat_template_kwargs, JSON")
    c = sub.add_parser("check"); c.add_argument("--problems", required=True); c.add_argument("--gen", required=True)
    c.add_argument("--out", required=True); c.add_argument("--timeout", type=int, default=10)
    c.add_argument("--set", choices=["humaneval", "lcb"], default="humaneval")
    c.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    gen(a) if a.cmd == "gen" else check(a)


if __name__ == "__main__":
    main()

"""Summary table of run-qwen4-abcd.sh: quality (coding, maths, tool calls), speed and tokens per answer per setup.

usage: python3 -I abcd_summary.py runs        (reads runs/abcd-*.jsonl, prints Markdown)"""
import collections
import json
import os
import statistics as st
import sys

SETUPS = ["A", "B", "C", "D"]


def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def med(xs, nd=1):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), nd) if xs else None


def summary(runs):
    out = {s: {} for s in SETUPS}
    for s in SETUPS:
        o = out[s]
        he = rows(f"{runs}/abcd-he-{s}.jsonl"); hv = rows(f"{runs}/abcd-he-{s}-verdicts.jsonl")
        o["humaneval"] = (sum(v["verdict"] == "pass" for v in hv), len(hv))
        o["he_tokens"] = med([r.get("predicted_n") for r in he], 0)
        o["he_tok_s"] = med([r.get("tok_s") for r in he])
        o["he_seconds"] = med([r.get("seconds") for r in he], 2)
        m = [r for r in rows(f"{runs}/abcd-math.jsonl") if r["tag"] == s]
        o["gsm8k"] = (sum(r["verdict"] == "pass" for r in m), len(m))
        o["math_tokens"] = med([r.get("predicted_n") for r in m], 0)
        o["math_tok_s"] = med([r.get("tok_s") for r in m])
        t = [r for r in rows(f"{runs}/abcd-tool.jsonl") if r["tag"] == s]
        for case in ("opencode-delete-all", "delete"):
            c = [r for r in t if r["scen"] == case]
            o[case] = (sum(bool(r["ok"]) for r in c), len(c))
        d = collections.defaultdict(list)
        for r in rows(f"{runs}/abcd-dec.jsonl"):
            if r["tag"] == s:
                d[r["scen"]].append(r["tok_s"])
        for k in ("chat", "code", "edit"):
            o[f"dec_{k}"] = med(d[k])
        p = collections.defaultdict(list)
        for r in rows(f"{runs}/abcd-pr.jsonl"):
            if r["tag"] == s and r.get("seconds") is not None:
                p[r["scen"]].append(r["seconds"])
        for k in ("new4k", "agent", "agent-replay"):
            o[f"pr_{k}"] = med(p[k], 2)
    return out


def frac(x):
    return f"{x[0]} / {x[1]}" if x and x[1] else "—"


def table(out):
    lines = ["| | " + " | ".join(SETUPS) + " |", "|---|" + "---|" * len(SETUPS)]
    spec = [("**Coding**: HumanEval pass (greedy)", "humaneval", frac),
            ("**Maths**: GSM8K pass (greedy)", "gsm8k", frac),
            ("**Agent**: OpenCode deletion edit correct", "opencode-delete-all", frac),
            ("**Agent**: simple delete edit correct", "delete", frac),
            ("decode chat tok/s", "dec_chat", str), ("decode code tok/s", "dec_code", str),
            ("decode edit tok/s", "dec_edit", str),
            ("HumanEval answer tok/s", "he_tok_s", str), ("GSM8K answer tok/s", "math_tok_s", str),
            ("tokens per HumanEval answer", "he_tokens", str), ("tokens per GSM8K answer", "math_tokens", str),
            ("seconds per HumanEval answer", "he_seconds", str),
            ("prompt new4k s", "pr_new4k", str), ("prompt agent s", "pr_agent", str),
            ("prompt agent-replay s", "pr_agent-replay", str)]
    for label, key, fmt in spec:
        lines.append(f"| {label} | " + " | ".join(fmt(out[s].get(key)) if out[s].get(key) is not None else "—"
                                                  for s in SETUPS) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table(summary(sys.argv[1] if len(sys.argv) > 1 else "runs")))

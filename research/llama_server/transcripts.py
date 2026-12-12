"""Readable transcripts of every PC-02 run: the prompts that were sent and the outputs that came back.

usage: python3 -I transcripts.py [--runs runs/pc02] [--out transcripts] [--humaneval HumanEval.jsonl.gz]
                                 [--lcb test6.jsonl] [--gsm8k gsm8k-test.jsonl]
Writes <out>/README.md (index), <out>/prompts.md (the test prompts) and one <out>/<family>.md per run family (the
file-name part before the first "-"): a table of every call with its numbers and verdict, then each distinct output
in full, once, with the calls that produced it. The run JSONL files stay the source of truth."""
import argparse
import collections
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def fence(text):
    """A backtick fence longer than any backtick run inside text."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(4, longest + 1)


def block(text, lang=""):
    f = fence(text)
    return f"{f}{lang}\n{text}\n{f}\n"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def family(path):
    return os.path.basename(path).split("-")[0].split(".")[0]


def num(v, nd=1):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def render_family(name, files):
    """Markdown for one family: per file a table of calls, then every distinct output once."""
    out = [f"# Run family `{name}`\n", "Source files (JSONL, the full records): " +
           ", ".join(f"`runs/pc02/{os.path.basename(f)}`" for f in files) + "\n"]
    texts = collections.OrderedDict()          # sha -> (text, [where])
    verdicts = {}
    for f in files:
        if f.endswith("-verdicts.jsonl"):
            for r in load(f):
                verdicts[(r.get("tag"), r.get("task_id"))] = r.get("verdict")
    for f in files:
        if f.endswith("-verdicts.jsonl"):
            continue
        rows = [r for r in load(f) if not r.get("summary")]   # conc.py batch summaries are not calls
        if not rows:
            continue
        out.append(f"\n## `{os.path.basename(f)}` ({len(rows)} calls)\n")
        is_gen = any("task_id" in r for r in rows)
        if is_gen:
            out.append("| tag | task | verdict | tokens | tok/s | drafted / accepted | output |\n|---|---|---|---|---|---|---|")
        else:
            out.append("| tag | scenario | run | prompt tokens | tokens | tok/s | s | drafted / accepted | output |\n"
                       "|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            text = r.get("text") or ""
            if r.get("tool_calls"):   # a tool-call answer: its calls are the output
                text = (text + "\n" if text else "") + "tool_calls: " + json.dumps(r["tool_calls"], ensure_ascii=False, indent=1)
            h = sha(text)
            where = f"{os.path.basename(f)} · {r.get('tag')} · {r.get('task_id') or r.get('scen')}" + (
                "" if is_gen else f" · {r.get('run', r.get('round', ''))}")
            texts.setdefault(h, (text, []))[1].append(where)
            drafts = f"{num(r.get('draft_n'))} / {num(r.get('accepted'))}" if r.get("draft_n") is not None else ""
            if is_gen:
                v = verdicts.get((r.get("tag"), r.get("task_id")), r.get("verdict") or "")
                if v == "fail" and "gold" in r:   # a graded answer (math_eval.py): what it gave and what was wanted
                    v = f"fail: got {r.get('extracted')}, gold {r.get('gold')}"
                out.append(f"| {r.get('tag')} | {r.get('task_id')} | {v} | {num(r.get('predicted_n'))} | "
                           f"{num(r.get('tok_s'))} | {drafts} | [{h}](#out-{h}) |")
            else:
                ptok = r.get("prompt_tokens", r.get("prompt_n"))
                out.append(f"| {r.get('tag')} | {r.get('scen')} | {r.get('run', r.get('round', ''))} | {num(ptok)} | "
                           f"{num(r.get('predicted_n'))} | {num(r.get('tok_s'))} | {num(r.get('seconds'), 2)} | {drafts} | "
                           f"[{h}](#out-{h}) |")
    out.append("\n## Outputs\nEach distinct output once, with every call that produced it.\n")
    for h, (text, where) in texts.items():
        out.append(f'<a id="out-{h}"></a>\n### Output {h}\n'
                   f"Produced by {len(where)} call(s): " + "; ".join(where) + "\n")
        out.append(block(text) if text else "_(empty output)_\n")
    return "\n".join(out) + "\n"


def render_prompts(humaneval=None, lcb=None, gsm8k=None, every=26):
    import decode
    import scen
    out = ["# Test prompts\n", "Generated from the benchmark code in this commit (`decode.py`, `scen.py`, `he.py`).\n",
           "## decode.py (greedy, up to 512 new tokens, thinking off)\n"]
    for name in ("chat", "code", "edit"):
        msgs = decode.messages(name)
        out.append(f"### {name}\n")
        for m in msgs:
            out.append(f"**{m['role']}:**\n")
            out.append(block(m["content"]))
    out.append("## client.py prompt-time scenarios (answers capped at 16 tokens)\n")
    out.append(block(scen.__doc__.strip()))
    out.append("Sizes are in tokens of the served model; the document text is the Markdown corpus `scen.CORPUS_GLOB` "
               "cut by a characters-per-token ratio measured with the server's /tokenize at run time, and every run "
               "starts with a salt line, so the exact prompt of a call is rebuilt by `scen.request(name, step, doc, "
               "salt)`. Fixed parts:\n")
    out.append("Agent tools: " + ", ".join(scen.AGENT_TOOLS) + "\n")
    out.append("Questions (round r uses question r mod 5):\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(scen.QUESTIONS)) + "\n")
    out.append("new4k ask:\n" + block(scen.ASK.strip()))
    import toolcall_probe
    out.append("## toolcall_probe.py (greedy, thinking off; the parsed tool call is the output)\n")
    for case in toolcall_probe.CASES:
        body = toolcall_probe.body(case)
        out.append(f"### {case}\n")
        for m in body["messages"]:
            out.append(f"**{m['role']}:**\n")
            out.append(block(m["content"]))
        out.append("**tools:**\n")
        out.append(block(json.dumps(body["tools"], indent=1), "json"))
    if humaneval and os.path.exists(humaneval):
        import he
        out.append("## HumanEval (he.py; prompt = he.ASK around each problem's prompt)\n")
        out.append(block(he.ASK))
        for p in he.load_problems(humaneval):
            out.append(f"### {p['task_id']}\n")
            out.append(block(p["prompt"], "python"))
    if gsm8k and os.path.exists(gsm8k):
        import math_eval
        out.append(f"## GSM8K (math_eval.py; every {every}th problem of the test set, greedy, thinking off)\n")
        out.append(block(math_eval.ASK))
        for p in [json.loads(l) for l in open(gsm8k) if l.strip()][::every]:
            out.append(f"### {p['task_id']} (gold {math_eval.gold(p['answer'])})\n")
            out.append(block(p["question"]))
    if lcb and os.path.exists(lcb):
        import he
        out.append("## LiveCodeBench test6 (he.py --set lcb; parts a / b)\n")
        for row in he.load_problems(lcb):
            msgs = he.lcb_messages(row)
            out.append(f"### {row.get('question_id', row.get('task_id', ''))} {row.get('question_title', '')} "
                       f"({row.get('difficulty', '')})\n")
            out.append(block(msgs[-1]["content"]))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "runs", "pc02"))
    ap.add_argument("--out", default=os.path.join(HERE, "transcripts"))
    ap.add_argument("--humaneval"); ap.add_argument("--lcb"); ap.add_argument("--gsm8k")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    fams = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.runs, "*.jsonl"))):
        fams[family(f)].append(f)
    index = ["# Transcripts of the PC-02 runs\n", "Prompts: [prompts.md](prompts.md). Results and conclusions: "
             "`../results.md`. Per run family, every call with its numbers and verdict, and every distinct output.\n",
             "| family | files | calls |\n|---|---|---|"]
    for name, files in sorted(fams.items()):
        with open(os.path.join(a.out, f"{name}.md"), "w") as fh:
            fh.write(render_family(name, files))
        calls = sum(sum(not r.get("summary") for r in load(f)) for f in files if not f.endswith("-verdicts.jsonl"))
        index.append(f"| [{name}]({name}.md) | {len(files)} | {calls} |")
    with open(os.path.join(a.out, "README.md"), "w") as fh:
        fh.write("\n".join(index) + "\n")
    with open(os.path.join(a.out, "prompts.md"), "w") as fh:
        fh.write(render_prompts(a.humaneval, a.lcb, a.gsm8k))
    print(f"{len(fams)} families -> {a.out}")


if __name__ == "__main__":
    main()

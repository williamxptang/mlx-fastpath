"""Why did LCB rows fail? For each non-pass row: kind, test index that failed, and the stderr / got-vs-want tail."""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import he
probs = {r["question_id"]: r for r in (json.loads(x) for x in open(sys.argv[1]) if x.strip())}
for gen in sys.argv[2:]:
    rows = [json.loads(l) for l in open(gen)]
    v = {json.loads(l)["task_id"]: json.loads(l)["verdict"] for l in open(gen.replace(".jsonl", "-verdicts.jsonl"))}
    for r in rows:
        if v[r["task_id"]] != "fail":
            continue
        p = he.lcb_problem(probs[r["task_id"]])
        with tempfile.TemporaryDirectory() as d:
            prog = os.path.join(d, "prog.py"); open(prog, "w").write(he.IMPORTS + r["code"])
            if p["kind"] == "functional":
                h = os.path.join(d, "h.py"); open(h, "w").write(he.HARNESS)
                argv = [sys.executable, "-I", h, prog, p["func_name"]]
            else:
                argv = [sys.executable, "-I", prog]
            for i, t in enumerate(p["tests"]):
                try:
                    o = subprocess.run(argv, input=t["input"], cwd=d, capture_output=True, text=True, timeout=6)
                except subprocess.TimeoutExpired:
                    print(gen, r["task_id"], p["kind"], f"test {i}/{len(p['tests'])}", "TIMEOUT"); break
                ok = o.returncode == 0 and (
                    (p["kind"] == "functional" and o.stdout.strip() and json.loads(o.stdout.strip().splitlines()[-1]) == json.loads(t["output"]))
                    or (p["kind"] == "stdin" and he.same_output(o.stdout, t["output"])))
                if not ok:
                    why = o.stderr.strip().splitlines()[-1][:120] if o.returncode else f"got {o.stdout.strip()[:60]!r} want {t['output'].strip()[:60]!r}"
                    print(gen.split('/')[-1], r["task_id"], p["kind"], f"test {i}/{len(p['tests'])}", why); break

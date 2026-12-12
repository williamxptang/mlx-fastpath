"""Tool-call probe: OpenCode-style edit calls through llama-server's tool-call parser.

usage: python3 -I toolcall_probe.py --url http://127.0.0.1:8080 --out runs/toolcall.jsonl --tag x [--runs 3]
Each case asks the model (greedy, thinking off) to make one `edit` call; the row records the raw answer, the parsed
tool calls and whether the arguments are the expected ones. The "delete" case needs an empty `newString`, the shape
upstream llama.cpp #33772 fixed in the Qwen3-Coder XML parser (an empty string argument swallowed the next one)."""
import argparse
import json
import time
import urllib.request

FILE = "import os\nimport sys\n\n\ndef main():\n    print(sys.argv)\n\n\nif __name__ == \"__main__\":\n    main()\n"
EDIT_TOOL = {"type": "function", "function": {
    "name": "edit", "description": "Replace oldString with newString in a file. newString may be empty to delete text.",
    "parameters": {"type": "object", "properties": {
        "filename": {"type": "string", "description": "path of the file"},
        "newString": {"type": "string", "description": "the replacement text (empty to delete)"},
        "oldString": {"type": "string", "description": "the exact text to replace"}},
        "required": ["filename", "newString", "oldString"]}}}
# OpenCode's own edit tool: filePath, oldString, newString, then the optional replaceAll after newString
OPENCODE_EDIT = {"type": "function", "function": {
    "name": "edit", "description": "Performs exact string replacements in files. newString may be empty to delete text.",
    "parameters": {"type": "object", "properties": {
        "filePath": {"type": "string", "description": "The absolute path to the file to modify"},
        "oldString": {"type": "string", "description": "The text to replace"},
        "newString": {"type": "string", "description": "The text to replace it with (must be different from oldString)"},
        "replaceAll": {"type": "boolean", "description": "Replace all occurrences of oldString (default false)"}},
        "required": ["filePath", "oldString", "newString"]}}}
CASES = {
    "delete": ("In foo.py, delete the line `import os` (it is unused). Use the edit tool once, with an empty newString.",
               lambda a: a.get("filename") == "foo.py" and a.get("newString") == "" and "import os" in a.get("oldString", "")),
    "replace": ("In foo.py, replace `print(sys.argv)` with `print(len(sys.argv))`. Use the edit tool once.",
                lambda a: a.get("filename") == "foo.py" and "print(len(sys.argv))" in a.get("newString", "")
                and "print(sys.argv)" in a.get("oldString", "")),
    "opencode-delete-all": ("In /src/foo.py, delete every line `import os` (there may be several). Use the edit tool once "
                            "with an empty newString and replaceAll set to true.",
                            lambda a: a.get("filePath") == "/src/foo.py" and a.get("newString") == ""
                            and "import os" in a.get("oldString", "") and a.get("replaceAll") is True),
}


def body(case):
    return {"messages": [
        {"role": "system", "content": "You are a coding agent. Act only through tool calls."},
        {"role": "user", "content": f"foo.py:\n```python\n{FILE}```\n\n{CASES[case][0]}"}],
        "tools": [OPENCODE_EDIT if case.startswith("opencode") else EDIT_TOOL], "max_tokens": 256, "temperature": 0.0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False}}


def judge(case, res):
    """-> (parsed arguments or None, ok)"""
    calls = (res.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
    if len(calls) != 1 or calls[0].get("function", {}).get("name") != "edit":
        return None, False
    try:
        args = json.loads(calls[0]["function"].get("arguments") or "{}")
    except json.JSONDecodeError:
        return None, False
    return args, bool(CASES[case][1](args))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--runs", type=int, default=3); ap.add_argument("--cases", nargs="+", default=list(CASES))
    a = ap.parse_args(argv)
    with open(a.out, "a") as f:
        for case in a.cases:
            for run in range(a.runs):
                req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body(case)).encode(),
                                             headers={"Content-Type": "application/json"})
                t0 = time.perf_counter()
                try:
                    with urllib.request.urlopen(req, timeout=600) as r:
                        res = json.load(r)
                    err = None
                except urllib.error.HTTPError as e:
                    res, err = {}, f"HTTP {e.code}: {e.read().decode()[:500]}"
                args, ok = judge(case, res)
                msg = (res.get("choices") or [{}])[0].get("message", {})
                row = {"tag": a.tag, "scen": case, "run": run, "ok": ok, "args": args, "error": err,
                       "text": msg.get("content") or "", "tool_calls": msg.get("tool_calls"), "finish": (res.get("choices") or [{}])[0].get("finish_reason"),
                       "seconds": round(time.perf_counter() - t0, 3)}
                f.write(json.dumps(row) + "\n"); f.flush()
                print(f"{a.tag} {case} r{run}: {'OK' if ok else 'WRONG'} args={json.dumps(args)[:160]} {err or ''}", flush=True)


if __name__ == "__main__":
    main()

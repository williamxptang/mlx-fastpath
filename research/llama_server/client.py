"""Prompt-cache benchmark client for llama.cpp's llama-server (fastpath Plan 4, step 1).

Sends the scenarios of scen.py to /v1/chat/completions (streamed, greedy, short answers) and writes one JSONL row
per call: scenario, round, prompt tokens, reused tokens (`timings.cache_n`), processed tokens (`timings.prompt_n`),
prompt_ms, TTFT, seconds per call and, with --ssh/--unit, the server's RSS and the checkpoint lines it logged during
the call. Checkpoint lines are trace level: the server must run with `-lv 4` (else the lists stay empty).

usage: python -I client.py --url http://<host>:8081 --out runs/base.jsonl --tag base \
           [--scen agent nar-replay] [--rounds 5] [--gen 16] [--unit fp-bench [--ssh <host>]]
           [--corpus 'notes/**/*.md'] [--nar-calls calls/]
Nothing but the Python standard library; runs from any folder (it imports scen.py beside it)."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scen  # noqa: E402

CREATED = re.compile(r"created context checkpoint (\d+) of (\d+) \(pos_min = (-?\d+), pos_max = (-?\d+), "
                     r"n_tokens = (\d+), size = ([\d.]+) MiB\)")
RESTORED = re.compile(r"restored context checkpoint \(pos_min = (-?\d+), pos_max = (-?\d+), n_tokens = (\d+), "
                      r"n_past = (\d+), size = ([\d.]+) MiB\)")
ERASED = re.compile(r"(erased invalidated|erasing old|erasing) context checkpoint")


def parse_stream(events):
    """events: (seconds since the request was sent, raw SSE line). Returns TTFT (first answer, thinking or tool-call piece),
    the answer and thinking text, and the last `timings` / `usage` objects the server sent."""
    ttft = None
    text, thinking, timings, usage = [], [], None, None
    for t, line in events:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            continue
        d = json.loads(payload)
        if "error" in d:
            raise RuntimeError(f"server error: {d['error']}")
        timings = d.get("timings") or timings
        usage = d.get("usage") or usage
        for c in d.get("choices", []):
            delta = c.get("delta", {})
            piece, think = delta.get("content") or "", delta.get("reasoning_content") or ""
            if (piece or think or delta.get("tool_calls")) and ttft is None:
                ttft = t
            text.append(piece)
            thinking.append(think)
    return {"ttft_s": ttft, "text": "".join(text), "thinking": "".join(thinking), "timings": timings, "usage": usage}


def parse_checkpoint_log(text):
    """Checkpoint events in llama-server's trace log (server-context.cpp create_checkpoint / get_reuse)."""
    created = [{"n_tokens": int(m[5]), "size_mib": float(m[6])} for m in CREATED.finditer(text)]
    restored = [{"n_tokens": int(m[3]), "n_past": int(m[4]), "size_mib": float(m[5])} for m in RESTORED.finditer(text)]
    return {"created": created, "restored": restored, "erased": len(ERASED.findall(text))}


def parse_io(text):
    """'<sectors read on the model's disk> <server major page faults>' as Remote.io prints it; None if unreadable."""
    try:
        sectors, majflt = (text or "").split()
        return {"sectors": int(sectors), "majflt": int(majflt)}
    except ValueError:
        return None


def io_delta(before, after):
    if before is None or after is None:
        return None
    return {"read_mb": round((after["sectors"] - before["sectors"]) * 512 / 1e6, 1),
            "majflt": after["majflt"] - before["majflt"]}


def row(tag, name, step, res, seconds, log=None, rss_mb=None, io=None):
    """One JSONL record. prompt_tokens = reused (cache_n) + processed (prompt_n), as llama-server counts them."""
    tm = res["timings"] or {}
    cache_n, prompt_n = tm.get("cache_n"), tm.get("prompt_n")
    total = cache_n + prompt_n if cache_n is not None and prompt_n is not None else None
    return {"tag": tag, "scen": name, "round": step, "prompt_tokens": total, "cache_n": cache_n, "prompt_n": prompt_n,
            "reuse": round(cache_n / total, 4) if total else None, "prompt_ms": tm.get("prompt_ms"),
            "ttft_s": None if res["ttft_s"] is None else round(res["ttft_s"], 3), "seconds": round(seconds, 3),
            "predicted_n": tm.get("predicted_n"), "rss_mb": rss_mb, "io": io,
            "checkpoints": log, "text": res["text"]}


class Remote:
    """The server's journal and memory (read-only): over ssh with a host, on this machine without one (the client
    running on the server's own machine). Without a unit every method returns None."""

    def __init__(self, host, unit):
        self.host, self.unit = host, unit

    def _sh(self, cmd):
        if not self.unit:
            return None
        argv = ["ssh", "-o", "ConnectTimeout=5", self.host, cmd] if self.host else ["bash", "-c", cmd]
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        return r.stdout if r.returncode == 0 else None

    def cursor(self):
        out = self._sh(f"journalctl -u {self.unit} -n 0 --show-cursor --no-pager")
        m = re.search(r"-- cursor: (\S+)", out or "")
        return m[1] if m else None

    def log_since(self, cursor):
        if cursor is None:
            return None
        return self._sh(f"journalctl -u {self.unit} --after-cursor '{cursor}' --no-pager -o cat")

    def io(self, disk):
        """Sectors read on `disk` (all of it: the model's disk should hold nothing else in use) and the server's
        major page faults, as parse_io reads them."""
        if not disk:
            return None
        return parse_io(self._sh(f"awk '$3==\"{disk}\"{{print $6}}' /proc/diskstats | tr '\\n' ' '; "
                                 f"awk '{{print $12}}' /proc/$(systemctl show -p MainPID --value {self.unit})/stat"))

    def rss_mb(self):
        out = self._sh(f"ps -o rss= -p $(systemctl show -p MainPID --value {self.unit})")
        return round(int(out.split()[0]) / 1024) if out and out.split() else None


def post(url, body):
    return urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})


def call(base, body, timeout=1800):
    t0 = time.perf_counter()
    with urllib.request.urlopen(post(base + "/v1/chat/completions", body), timeout=timeout) as resp:
        res = parse_stream((time.perf_counter() - t0, raw.decode()) for raw in resp)
    return res, time.perf_counter() - t0


def chars_per_token(base, text):
    with urllib.request.urlopen(post(base + "/tokenize", {"content": text}), timeout=60) as r:
        n = len(json.load(r)["tokens"])
    return len(text) / n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="server root, e.g. http://<host>:8081")
    ap.add_argument("--out", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--scen", nargs="+", default=scen.SCENARIOS, choices=scen.SCENARIOS)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--gen", type=int, default=16, help="max answer tokens (the prompt is what is measured)")
    ap.add_argument("--kwargs", default='{"enable_thinking": false}', help="chat_template_kwargs, JSON")
    ap.add_argument("--salt", default=None, help="first line of every scenario (default: tag + start time)")
    ap.add_argument("--ssh", help="server host for the journal and RSS; omit when running on the server's machine")
    ap.add_argument("--unit", help="systemd unit of the server (its journal and RSS)")
    ap.add_argument("--disk", help="block device of the model (e.g. sda): MB read from it and major faults per call")
    ap.add_argument("--corpus", default=scen.CORPUS_GLOB, help="glob of the Markdown corpus")
    ap.add_argument("--nar-calls", default=scen.NAR_CALLS, help="folder of NAR's *-gm-prompt.txt files")
    a = ap.parse_args(argv)
    base = a.url.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
        model = json.load(r)["data"][0]["id"]
    text = scen.load_corpus(a.corpus)
    doc = scen.Doc(text, chars_per_token(base, text[:40000]))
    salt = a.salt if a.salt is not None else f"[{a.tag} {time.strftime('%Y%m%d-%H%M%S')}]\n"
    remote = Remote(a.ssh, a.unit)
    print(f"{a.tag}: model {model}, {doc.cpt:.2f} chars/token", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as f:
        for name in a.scen:
            for step in range(scen.n_steps(name, a.rounds, a.nar_calls)):
                body = dict(scen.request(name, step, doc, salt, a.nar_calls), model=model, max_tokens=a.gen, temperature=0.0,
                            stream=True, chat_template_kwargs=json.loads(a.kwargs))
                cur, io0 = remote.cursor(), remote.io(a.disk)
                res, secs = call(base, body)
                io1 = remote.io(a.disk)
                log = remote.log_since(cur)
                rec = row(a.tag, name, step, res, secs, parse_checkpoint_log(log) if log is not None else None,
                          remote.rss_mb(), io_delta(io0, io1))
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(f"{a.tag} {name} r{step}: prompt {rec['prompt_tokens']} reused {rec['cache_n']} "
                      f"({rec['reuse']}) ttft {rec['ttft_s']}s io {rec['io']}", flush=True)


if __name__ == "__main__":
    main()

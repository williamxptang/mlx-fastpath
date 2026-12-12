"""How clearly a Breeze build speaks (Plan 4 part D5): every sample breeze_timings.py wrote (<tag>-<voice>-<text>-<run>.wav)
is transcribed by dictation and compared with the text it read, exactly as the read-aloud app's tts_roundtrip.py does it (its
asr_bench.py: Qwen3-ASR-1.7B Q8_0 on the GPU through llama-server, language auto, the same prompt, normalisation and
character edit distance; imported from the read-aloud app's speech folder, read-only). Then one verdict per tag against the base.

Breeze is not repeatable at a fixed seed on the GPU, so a change passes on character error rate (CER), not on equal
audio. The rule, fixed before the run: a tag passes if its CER over all samples is at most the base's plus the larger of
0.5 points and the base's own spread (the highest minus the lowest CER of its runs), over the same samples: a tag
with a sample the base lacks, or without one the base has, fails (a missing hard text would lower its CER).
The gate resolves what the base's spread allows: with a noisy base it cannot see small losses (state its limit).

usage (on PC-02, the read-aloud app's venv: it has opencc):
  <pc>/EVO/venv/readaloud/bin/python -I breeze_roundtrip.py --wav-dir <dir> --readaloud-speech <pc>/EVO/llama.cpp/speech \
      --out roundtrip.jsonl [--base base]
"""
import argparse
import base64
import json
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

NAME = re.compile(r"^(?P<tag>.+)-(?P<voice>rose|tom)-(?P<text>en-short|zh-short|mixed|en-long|zh-long)-(?P<run>\d+)$")
MIN_MARGIN = 0.005   # half a point of CER


def parse_name(stem):
    """tag, voice, text, run of a breeze_timings.py wav; None for any other file"""
    m = NAME.match(stem)
    return None if not m else (m["tag"], m["voice"], m["text"], int(m["run"]))


def cer(rows):
    """character errors over reference characters, all rows pooled"""
    chars = sum(r["ref_chars"] for r in rows)
    if chars == 0:
        raise ValueError("no reference characters")
    return sum(r["char_err"] for r in rows) / chars


def verdicts(rows, base="base", expect=()):
    """per tag: pooled CER, per-run CERs, and pass/fail against the base by the rule in the module docstring;
    a tag in expect without any rows fails (the thing under test never produced a sample)"""
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["tag"]].append(r)
    if base not in by_tag:
        raise ValueError(f"no rows of the base tag {base!r}")

    def per_run(rs):
        runs = defaultdict(list)
        for r in rs:
            runs[r["run"]].append(r)
        return {run: round(cer(v), 4) for run, v in sorted(runs.items())}

    def samples(rs):
        return {(r["voice"], r["text"], r["run"]) for r in rs}

    base_cer, base_runs, base_set = cer(by_tag[base]), per_run(by_tag[base]), samples(by_tag[base])
    margin = max(MIN_MARGIN, max(base_runs.values()) - min(base_runs.values()))
    out = {}
    for tag, rs in sorted(by_tag.items()):
        c = cer(rs)
        same = samples(rs) == base_set and len(rs) == len(by_tag[base])
        out[tag] = {"cer": round(c, 4), "runs": per_run(rs), "samples": len(rs), "same_samples_as_base": same,
                    "limit": round(base_cer + margin, 4), "passes": tag == base or (same and c <= base_cer + margin)}
    for tag in expect:
        if tag not in out:
            out[tag] = {"cer": None, "samples": 0, "same_samples_as_base": False, "passes": False}
    return out


def exit_on_sigterm():
    """turn SIGTERM (timeout's signal) into SystemExit, so the finally that stops the ASR server runs"""
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)


def exit_code(verdict):
    """0 when every tag passes the rule, 1 otherwise (the run script then reports a failed check)"""
    return 0 if all(v["passes"] for v in verdict.values()) else 1


def our_texts():
    """the texts the samples were asked to read (breeze_timings.py, next to this file; -I leaves this folder off
    sys.path, so it is put there)"""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from breeze_timings import TEXTS
    return TEXTS


def port_in_use(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def transcribe(wav_dir, readaloud_speech, out_path):
    sys.dont_write_bytecode = True    # the read-aloud app's folder is read-only to us: no __pycache__ there
    sys.path.insert(0, str(readaloud_speech))
    import asr_bench as A    # the read-aloud app's: the ASR server, prompt, normalisation and edit distance
    import tts_bench as T    # the read-aloud app's: the texts it checks against
    for key, text in our_texts().items():
        if A.norm(text) != A.norm(T.TEXTS[key]):
            sys.exit(f"the {key} text the samples read differs from the read-aloud app's reference")

    wavs = [(w, parse_name(w.stem)) for w in sorted(Path(wav_dir).glob("*.wav"))]
    wavs = [(w, p) for w, p in wavs if p]
    if not wavs:
        sys.exit(f"no breeze_timings.py samples in {wav_dir}")
    text_model, mmproj = A.BUILDS["Q8_0"]
    if port_in_use(A.PORT):
        sys.exit(f"port {A.PORT} is in use: another server would answer for ours")
    log = open(Path(out_path).with_suffix(".server.log"), "w")    # closed in the finally below
    srv = subprocess.Popen([str(A.BIN), "-m", str(A.GG / text_model), "--mmproj", str(A.GG / mmproj), "--port",
                            str(A.PORT), "--host", "127.0.0.1", "-c", "8192", "-np", "1", "--no-webui", "-ngl", "99"],
                           stdout=log, stderr=subprocess.STDOUT, env=A.SERVER_ENV)
    rows = []
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None or time.time() - t0 > 300:
                sys.exit("the ASR server did not start")
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{A.PORT}/health", timeout=2)).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(0.5)
        with open(out_path, "w") as out:
            for w, (tag, voice, text, run) in wavs:
                audio = base64.b64encode(w.read_bytes()).decode()
                r = A.post("/completion", {"prompt": {"prompt_string": A.PROMPT, "multimodal_data": [audio]},
                                           "n_predict": 1024, "temperature": 0, "cache_prompt": False}, timeout=300)
                raw = r["content"]
                m = A.TAG.match(raw)
                hyp = re.sub(r"<\|[^|]*\|>", "", raw[m.end():] if m else raw).strip()
                rn, hn = A.norm(T.TEXTS[text]), A.norm(hyp)
                row = dict(tag=tag, voice=voice, text=text, run=run, ref_chars=len(rn), char_err=A.edits(rn, hn),
                           lang=m.group(1) if m else "(none)", hyp=hyp, wav=w.name)
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
    finally:
        srv.terminate()
        try:
            srv.wait(20)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
        log.close()
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--readaloud-speech", required=True, help="the read-aloud app's speech folder (asr_bench.py, tts_bench.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="base")
    ap.add_argument("--expect", nargs="*", default=[], help="tags that must have samples (the configs under test)")
    a = ap.parse_args(argv)
    exit_on_sigterm()
    rows = transcribe(a.wav_dir, a.readaloud_speech, a.out)
    verdict = verdicts(rows, a.base, a.expect)
    print(json.dumps(verdict, indent=1))
    return exit_code(verdict)


if __name__ == "__main__":
    sys.exit(main())

"""What a GPU hand-over costs with `--sleep-mode context` (Patch E): one long conversation, a sleep, another program
taking the freed GPU memory (Breeze's 4.3 GB), a wake, the same conversation again. Runs on PC-02 next to a server
started with --sleep-mode context --sleep-idle-seconds N; prints one JSON line per step and a summary.

usage: sleep_probe.py --url http://127.0.0.1:8081 --pid <server pid> --tokens 36000 --corpus 'corpus/**/*.md'
"""
import argparse
import glob
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

HOG = """# fp-sleep-probe-hog: the marker run-qwen4-sleep.sh kills a left-over hog by
import ctypes, sys, time
rt = ctypes.CDLL(sys.argv[1])
n = int(sys.argv[2]) * 1024 * 1024
free, total = ctypes.c_size_t(), ctypes.c_size_t()
rt.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
if sys.argv[3] == "leave":
    n = free.value - n
p = ctypes.c_void_p()
ok = rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)) == 0
print("ready" if ok else "refused", flush=True)
time.sleep(3600 if ok else 0)
"""


def request(url, path, body=None, timeout=1800):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}"), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.time() - t0


def gpu_mib(pid):
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         check=True, capture_output=True, text=True).stdout
    return sum(int(m) for p, m in (l.split(",") for l in out.splitlines()) if int(p) == pid)


def gpu_free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         check=True, capture_output=True, text=True).stdout
    return int(out.split()[0])


def mem_available_mib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def hog(cudart, mib, how):
    """another program takes mib of GPU memory ("take") or all but mib ("leave"); None if the allocation is refused"""
    p = subprocess.Popen([sys.executable, "-I", "-c", HOG, cudart, str(mib), how], stdout=subprocess.PIPE, text=True)
    if p.stdout.readline().strip() != "ready":
        p.wait()
        return None
    return p


def release(h):
    """the other program exits (its GPU memory comes back); a no-op if its allocation was refused"""
    if h:
        h.kill()
        h.wait()


def prompt_tokens(url, corpus, n):
    """the first n tokens of the corpus files, in sorted order (the same prompt every run)"""
    files = sorted(glob.glob(corpus, recursive=True))
    if not files:
        raise SystemExit(f"no files match {corpus}")
    tokens = []
    for f in files:
        with open(f, errors="replace") as fh:
            status, body, _ = request(url, "/tokenize", {"content": fh.read()})
        assert status == 200, body
        tokens += body["tokens"]
        if len(tokens) >= n:
            return tokens[:n]
    raise SystemExit(f"the corpus has {len(tokens)} tokens, fewer than {n}")


def step(name, status, body, seconds, **extra):
    t = body.get("timings", {}) if isinstance(body, dict) else {}
    row = {"step": name, "status": status, "seconds": round(seconds, 2),
           "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "prompt_s": round(t.get("prompt_ms", 0) / 1000, 2),
           "tok_s": round(t.get("predicted_per_second", 0), 1), "draft_n": t.get("draft_n"),
           "draft_accepted": t.get("draft_n_accepted"), **extra}
    print(json.dumps(row), flush=True)
    return row


def summary(rows):
    """the hand-over in a few numbers; rows are step() rows by name"""
    by = {r["step"]: r for r in rows}
    awake, woken = by["again-awake"], by["after-wake"]
    return {
        "prefill_cold_s": by["first"]["prompt_s"],
        "gpu_mib_awake": by["sleep"]["gpu_mib_awake"], "gpu_mib_asleep": by["sleep"]["gpu_mib_asleep"],
        "sleep_s": by["sleep"]["seconds"], "breeze_fits": by["hog"]["fits"],
        "wake_and_answer_s": woken["seconds"], "same_prompt_awake_s": awake["seconds"],
        "wake_cost_s": round(woken["seconds"] - awake["seconds"], 2),
        # kept = the wake reused as much of the prompt as the server did awake; the answer may still differ from the
        # awake one, since the MoE cache starts empty after a wake and moves expert work between CPU and GPU (other
        # rounding): it is compared with the first, cold answer too
        "conversation_kept": woken["cache_n"] == awake["cache_n"],
        "same_answer_as_awake": woken["content"] == awake["content"],
        "same_answer_as_cold_first": woken["content"] == by["first"]["content"],
        "tok_s_awake": awake["tok_s"], "tok_s_first_after_wake": woken["tok_s"], "tok_s_warm_again": by["warm"]["tok_s"],
        "no_room_status": by["no-room"]["status"], "no_room_s": by["no-room"]["seconds"],
        "after_no_room_status": by["after-no-room"]["status"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--pid", type=int, required=True, help="the server's pid (its GPU memory)")
    ap.add_argument("--tokens", type=int, default=36000)
    ap.add_argument("--corpus", required=True, help="glob of text files for the prompt")
    ap.add_argument("--breeze-mib", type=int, default=4300, help="what the other program allocates while the server sleeps")
    ap.add_argument("--cudart", default=(glob.glob("/usr/local/cuda*/lib64/libcudart.so") + [""])[0])
    a = ap.parse_args(argv)

    prompt = prompt_tokens(a.url, a.corpus, a.tokens)
    body = {"prompt": prompt, "id_slot": 0, "n_predict": 128, "temperature": 0, "cache_prompt": True}
    rows = []

    def complete(name, **extra):
        status, res, s = request(a.url, "/completion", body)
        row = step(name, status, res, s, content=res.get("content") if status == 200 else res.get("error"), **extra)
        rows.append(row)
        return row

    complete("first")
    complete("again-awake")
    awake, ram_awake = gpu_mib(a.pid), mem_available_mib()
    status, res, s = request(a.url, "/sleep", {})
    assert status == 200, res
    rows.append(step("sleep", status, res, s, gpu_mib_awake=awake, gpu_mib_asleep=gpu_mib(a.pid),
                     gpu_free_mib=gpu_free_mib(), ram_available_mib_awake=ram_awake, ram_available_mib_asleep=mem_available_mib()))
    h = hog(a.cudart, a.breeze_mib, "take")
    try:
        rows.append(step("hog", 0, {}, 0, fits=h is not None, gpu_free_mib_with_it=gpu_free_mib()))
    finally:
        release(h)
    complete("after-wake")
    complete("warm")

    status, res, _ = request(a.url, "/sleep", {})
    assert status == 200, res
    h = hog(a.cudart, 64, "leave")
    try:
        complete("no-room")
    finally:
        release(h)
    complete("after-no-room")

    print(json.dumps({"summary": summary(rows)}), flush=True)


if __name__ == "__main__":
    main()

"""Keep the most used MoE experts of a GGUF model in RAM while llama-server reads the model through the page cache.

llama-server with --load-mode mmap leaves the experts in the page cache, where the kernel drops whatever it needs for
other programs; --load-mode none copies all of them into RAM. This sits between the two: it maps the model file and
mlock()s the byte ranges of the most used (layer, expert) pairs, so those pages stay in the page cache (shared with
the server's own mapping) and the rest of the RAM stays free. Each expert is one contiguous slice of its layer's
ffn_gate_exps / ffn_up_exps / ffn_down_exps tensor (the expert is the outermost dimension).

usage:
  python3 -I expert_lock.py plan --gguf model-00001.gguf --trace runs/moe-trace.bin --gib 10 --out pairs.json
  python3 -I expert_lock.py lock --gguf model-00001.gguf --pairs pairs.json [--ready FILE]
plan ranks the pairs by their decode uses in a MoE cache trace (moe_trace.py; lookups of at most 8 tokens, the
speed-critical path) and keeps the most used ones that fit in --gib. lock locks them, writes a one-line JSON summary
to --ready (and stdout) and then sleeps until it is stopped; stopping it unlocks them. Run it in the server's unit
(it needs LimitMEMLOCK=infinity, and the locked pages count against the unit's MemoryMax).
Reads the GGUF with llama.cpp's gguf-py (--gguf-py, needs numpy)."""
import argparse
import collections
import ctypes
import json
import os
import re
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PAGE = 4096
EXPS = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def expert_tensors(path, gguf_py="<pc>/EVO/llama.cpp/source/gguf-py"):
    """-> [{layer, name, offset, nbytes, n_expert}] for every expert tensor of the file (offset: absolute in the file)"""
    sys.path.insert(0, gguf_py)
    import gguf
    out = []
    for t in gguf.GGUFReader(path).tensors:
        m = EXPS.match(t.name)
        if m:
            out.append({"layer": int(m.group(1)), "name": t.name, "offset": int(t.data_offset),
                        "nbytes": int(t.n_bytes), "n_expert": int(t.shape[-1])})
    return out


def pair_bytes(tensors):
    """-> layer -> bytes of one expert of that layer (its slice of every expert tensor of the layer)"""
    out = collections.Counter()
    for t in tensors:
        assert t["nbytes"] % t["n_expert"] == 0, t["name"]
        out[t["layer"]] += t["nbytes"] // t["n_expert"]
    return out


def decode_counts(lookups):
    """MoE cache trace lookups (layer, experts per token, ids) -> Counter (layer, expert) -> decode uses"""
    c = collections.Counter()
    for il, used, ids in lookups:
        if len(ids) // used <= 8:
            c.update((il, e) for e in ids)
    return c


def pick(counts, per_layer_bytes, budget):
    """The most used pairs whose bytes fit in budget, most used first (ties: lower layer, then lower expert).
    Pairs of layers the file does not have, and pairs never used, are not picked."""
    out, total = [], 0
    for (il, e), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        cost = per_layer_bytes.get(il, 0)
        if n <= 0 or cost == 0:
            continue
        if total + cost <= budget:
            out.append((il, e)); total += cost
    return out


def ranges(tensors, pairs, page=PAGE):
    """Byte ranges [start, end) of the file holding the pairs, widened to whole pages and merged where they touch."""
    want = collections.defaultdict(set)
    for il, e in pairs:
        want[il].add(e)
    raw = []
    for t in tensors:
        size = t["nbytes"] // t["n_expert"]
        for e in want.get(t["layer"], ()):
            if not 0 <= e < t["n_expert"]:
                raise ValueError(f"expert {e} not in {t['name']}")
            s = t["offset"] + e * size
            raw.append((s // page * page, -(-(s + size) // page) * page))
    merged = []
    for s, e in sorted(raw):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [tuple(r) for r in merged]


def plan_pairs(plan, tensors):
    """the (layer, expert) pairs of a lock plan, if the plan was made for this file: a plan records the expert bytes of
    the file it was made from, and another quant of the same model has other ones (its pairs would still lock, but
    the ones planned for another file's bytes). The check is on the byte total; which experts are most used comes from
    the trace the plan was made from."""
    want, have = plan.get("info", {}).get("expert_bytes"), sum(t["nbytes"] for t in tensors)
    if want != have:
        raise ValueError(f"lock plan made for another model file: its experts are {want} bytes, this file's {have}")
    return [tuple(x) for x in plan["pairs"]]


def lock_ranges(path, rngs):
    """mlock the ranges of a read-only shared mapping of the file. -> (mapping address, bytes locked). The mapping
    and the locks last until the process ends."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    prot_read, map_shared = 1, 1                         # the same on Linux and macOS
    addr = libc.mmap(None, size, prot_read, map_shared, fd, 0)
    os.close(fd)
    if addr in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), "mmap failed")
    locked = 0
    for s, e in rngs:
        e = min(e, size)
        if libc.mlock(addr + s, e - s) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"mlock failed after {locked} bytes ({os.strerror(err)}); "
                               "is the memlock limit raised (LimitMEMLOCK=infinity)?")
        locked += e - s
    return addr, locked


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--gguf", required=True); p.add_argument("--trace", required=True)
    p.add_argument("--gib", type=float, required=True); p.add_argument("--out", required=True)
    p.add_argument("--gguf-py", default="<pc>/EVO/llama.cpp/source/gguf-py")
    k = sub.add_parser("lock")
    k.add_argument("--gguf", required=True); k.add_argument("--pairs", required=True); k.add_argument("--ready")
    k.add_argument("--gguf-py", default="<pc>/EVO/llama.cpp/source/gguf-py")
    a = ap.parse_args(argv)
    tensors = expert_tensors(a.gguf, a.gguf_py)
    per = pair_bytes(tensors)
    if a.cmd == "plan":
        import moe_trace
        _, lookups = moe_trace.read_trace(a.trace)
        counts = decode_counts(lookups)
        pairs = pick(counts, per, a.gib * 2**30)
        covered = sum(counts[p] for p in pairs) / max(1, sum(counts.values()))
        nbytes = sum(per[il] for il, _ in pairs)
        info = {"gib": a.gib, "pairs": len(pairs), "of_pairs": sum(t["n_expert"] for t in tensors) // 3,
                "bytes": nbytes, "expert_bytes": sum(t["nbytes"] for t in tensors),
                "decode_uses_covered": round(covered, 4), "trace": os.path.basename(a.trace)}
        with open(a.out, "w") as fh:
            json.dump({"info": info, "pairs": pairs}, fh)
        print(json.dumps(info))
        return
    pairs = plan_pairs(json.load(open(a.pairs)), tensors)
    t0 = time.time()
    _, locked = lock_ranges(a.gguf, ranges(tensors, pairs))
    line = json.dumps({"locked_bytes": locked, "pairs": len(pairs), "seconds": round(time.time() - t0, 1)})
    print(line, flush=True)
    if a.ready:
        with open(a.ready, "w") as fh:
            fh.write(line + "\n")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        signal.pause()


if __name__ == "__main__":
    main()

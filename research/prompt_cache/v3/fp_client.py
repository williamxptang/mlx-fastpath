"""mlx-fastpath in-process, same prompts and record format as client.py.
Loads with fp.load (load before importing optiq), same weights as the servers (n2=False).
Caps: MLX memory limit 9 GB, cache 1 GB; watchdog exits on footprint > 11 GB or swap growth > 128 MB.
TTFT = engine prefill_time_s (no HTTP); decode = generated / decode_time_s. No prefix cache: repeat = cold."""
import argparse, glob, json, os, re, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--tag", default="fastpath")
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--gen", type=int, default=32)
ap.add_argument("--norm-shift", choices=["rule", "optiq"], default="rule")
ap.add_argument("--no-cache", action="store_true")
ap.add_argument("--depth", type=int, default=None)
ap.add_argument("--ar", action="store_true", help="fastpath generate_ar (pipelined plain decoding, no cache)")
ap.add_argument("--mem-limit-gb", type=float, default=4.0)
ap.add_argument("--kill-gb", type=float, default=5.5)
ap.add_argument("--step", type=int, default=None, help="prefill chunk size (default fastpath's 1024)")
a = ap.parse_args()


def swap_mb():
    return float(re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout).group(1))


SWAP0 = swap_mb()
PEAK = [0.0]


def watchdog():
    pid = os.getpid()
    while True:
        out = subprocess.run(["footprint", str(pid)], capture_output=True, text=True).stdout
        m = re.search(r"phys_footprint:\s*([\d.]+)\s*(GB|MB|KB)", out)
        if m:
            gb = float(m.group(1)) * {"GB": 1, "MB": 1 / 1024, "KB": 1 / 2**20}[m.group(2)]
            PEAK[0] = max(PEAK[0], gb)
            sw = swap_mb()
            if gb > a.kill_gb or sw > SWAP0 + 64:
                print(f"WATCHDOG: footprint {gb:.1f} GB, swap {sw:.0f} MB (start {SWAP0:.0f}), exiting", flush=True)
                os._exit(3)
        time.sleep(0.25)


threading.Thread(target=watchdog, daemon=True).start()

import mlx_fastpath as fp  # noqa: E402  (does not import optiq)

MODEL = "<staging>/plan3-m5/models/Qwen3.5-2B-oQ4e-mtp"
import optiq.runtime.mtp.mtp_patch as _mp
if a.norm_shift == "rule":   # Plan 3 loader rule: an embedded oQ head is already folded, no +1
    _mp._shift_norms = lambda w: w
# Plan 3 loader rule (spike version): oQ gives some head layers their own bits in config["quantization"]
_QCFG = json.load(open(os.path.join(MODEL, "config.json"))).get("quantization", {})
import struct as _struct
_QKEYS = set()
for _f in os.listdir(MODEL):
    if _f.endswith(".safetensors"):
        with open(os.path.join(MODEL, _f), "rb") as _fh:
            _n = _struct.unpack("<Q", _fh.read(8))[0]
            _QKEYS |= {k[:-len(".scales")] for k in json.loads(_fh.read(_n)) if k.endswith(".scales") and "mtp." in k}


def _quantize_mtp_per_layer(mtp, contract):
    import mlx.nn as nn
    if contract.mtp_quant_bits is None:
        return

    def predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        if ("language_model.mtp." + path) not in _QKEYS and ("mtp." + path) not in _QKEYS:
            return False                                 # stored unquantized in the file (e.g. fc)
        o = _QCFG.get("language_model.mtp." + path) or _QCFG.get("mtp." + path)
        if isinstance(o, dict):
            return {"group_size": o["group_size"], "bits": o["bits"], "mode": o.get("mode", "affine")}
        return {"group_size": contract.mtp_quant_group_size, "bits": contract.mtp_quant_bits,
                "mode": contract.mtp_quant_mode}
    nn.quantize(mtp, class_predicate=predicate)


_mp._quantize_mtp_module = _quantize_mtp_per_layer
eng = fp.load(MODEL, memory_limit_gb=a.mem_limit_gb, n2=False)
PC = None if a.no_cache else fp.PromptCache(max_bytes=int(1.5 * 2**30))
applied = fp.apply()
import mlx.core as _mxr, mlx_fastpath.prompt_cache as _pcr
RELEASES = []                                   # (pool GB before, seconds) of every clear_cache the cache asks for
_orig_release = _pcr.PromptCache._release
def _release(self):
    pool = _mxr.get_cache_memory()
    t = time.perf_counter(); _orig_release(self); _mxr.synchronize()
    if _mxr.get_cache_memory() < pool:
        RELEASES.append((round(pool / 2**30, 3), round(time.perf_counter() - t, 4)))
_pcr.PromptCache._release = _release
import mlx_fastpath.prefill as _pf
if a.step:
    _pf._state["step"] = a.step
PHASES = []
if os.environ.get("FP_TRIEFIX"):
    import trie_fix
    from mlx_lm.models.cache import PromptTrie as _PT
    _PT.search = trie_fix.search
    print("trie fix on", flush=True)
if os.environ.get("FP_PROFILE"):
    import mlx_fastpath.prompt_cache as _pcm, mlx.core as _mx0
    def _timed(name, fn):
        def w(*args, **kw):
            _mx0.synchronize(); t = time.perf_counter(); out = fn(*args, **kw); _mx0.synchronize()
            PHASES.append((name, round(time.perf_counter() - t, 4))); return out
        return w
    _pcm.PromptCache.fetch = _timed("fetch", _pcm.PromptCache.fetch)
    _pcm.PromptCache.save = _timed("save", _pcm.PromptCache.save)
    _pcm.PromptCache.fit = _timed("fit", _pcm.PromptCache.fit)
    _orig_inner = None
    def _wrap_inner(eng):
        f = eng._inner
        def w(x, cache=None):
            _mx0.synchronize(); t = time.perf_counter(); out = f(x, cache=cache)
            _mx0.eval([c.state for c in cache]); _mx0.synchronize()
            PHASES.append((f"chunk{x.shape[1]}", round(time.perf_counter() - t, 4))); return out
        eng._inner = w
print("prefill step", _pf._state.get("step"), "mem limit GB", a.mem_limit_gb, flush=True)
print("applied:", applied, "load peak GB", round(PEAK[0], 2), flush=True)
tok = eng.tokenizer

docs = sorted(glob.glob("<staging>/Kmic-68/research/261118-transferable-ideas/**/*.md", recursive=True))
corpus = tok.encode("\n\n".join(open(p).read() for p in docs) * 3, add_special_tokens=False)
ASK = "\n\nSummarize the document above as a numbered list of its key findings, with numbers."
SHORT = "Explain, step by step, how a CPU cache works and why cache lines matter for performance."


def ids_for(text):
    msgs = [{"role": "user", "content": text}] if isinstance(text, str) else text
    return tok.encode(tok.apply_chat_template(msgs, tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)


def body(n, r):
    head = f"[benchmark run {r}]\n"
    return head + (SHORT if n == 0 else tok.decode(corpus[:n]) + ASK)


def call(text):
    ids = ids_for(text)
    if a.ar:
        t0 = time.perf_counter()
        out = fp.generate_ar(eng, ids, max_tokens=a.gen)
        return dict(ttft_s=None, prompt_tokens=len(ids), completion_tokens=len(out["tokens"]), chunks=None,
                    decode_tok_s=round(out["tok_s"], 2), prefill_tok_s=None, mode="AR-pipelined", depth=0,
                    accept=None, wall_s=round(time.perf_counter() - t0, 3), text=tok.decode(out["tokens"]))
    kw = {} if a.depth is None else {"depth": a.depth}
    PHASES.clear()
    st = fp.generate(eng, ids, max_tokens=a.gen, cache=PC, **kw)
    dec = st.generated_tokens / st.decode_time_s if st.decode_time_s else None
    return dict(ttft_s=round(st.prefill_time_s, 3), prompt_tokens=len(ids), completion_tokens=st.generated_tokens,
                chunks=None, decode_tok_s=round(dec, 2) if dec else None,
                prefill_tok_s=round(len(ids) / st.prefill_time_s, 1) if st.prefill_time_s else None,
                mode=st.mode, depth=st.depth,
                accept=round(st.drafts_accepted / st.drafts_attempted, 3) if st.drafts_attempted else None,
                text=st.text, phases=list(PHASES))


if os.environ.get("FP_PROFILE"):
    _wrap_inner(eng)
call(f"[warm-up {a.tag}] Say hello in one sentence.")
sys.path.insert(0, "<staging>/plan3-m5/v2")
import scen
PKGV = open(os.path.join(os.path.dirname(os.path.dirname(fp.__file__)), "VERSION")).readline().strip()
corpus2 = scen.corpus_ids(tok)
with open(a.out, "a") as f:
    for r in range(a.rounds):
        for sc in (os.environ.get("SCEN", "").split(",") if os.environ.get("SCEN") else scen.SCENARIOS):
            res = call(scen.messages(tok, corpus2, sc, r))
            import mlx.core as _mx
            mem = dict(active_gb=round(_mx.get_active_memory() / 2**30, 3), pc_gb=round(PC.nbytes / 2**30, 3) if PC else 0.0,
                       pc_entries=len(PC) if PC else 0, reused=(PC.last or {}).get("reused") if PC else 0,
                       pool_gb=round(_mx.get_cache_memory() / 2**30, 3), releases=list(RELEASES))
            RELEASES.clear()
            f.write(json.dumps(dict(tag=a.tag, round=r, scen=sc, peak_gb=round(PEAK[0], 2), version=PKGV, **mem, **res)) + "\n"); f.flush()
            print(f"{a.tag} r{r} {sc}: ttft {res['ttft_s']}s prompt {res['prompt_tokens']} reused {mem['reused']} "
                  f"decode {res['decode_tok_s']} pc {mem['pc_gb']}/{mem['pc_entries']} peak {PEAK[0]:.1f} GB v{PKGV}", flush=True)

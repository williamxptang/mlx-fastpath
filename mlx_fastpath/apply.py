"""One entry point: apply the measured speedups, or refuse on untested package versions."""
import warnings
from importlib.metadata import PackageNotFoundError, version

from . import assistant, attention, draft, prefill, prompt_cache

# Versions every speedup here was measured and audited on (M5, 2026-11-19; re-validated on Qwen3.5 0.8B/2B + Gemma 4 E2B, 2026-11-22).
TESTED = {"mlx": "0.32.4", "mlx-lm": "0.32.2", "mlx-optiq": "0.8.5"}
LONG_CONTEXT = 24_000  # above this, the 4-bit KV path beats bf16 MTP (16k: bf16 wins, 32k: 4-bit wins)


def installed_versions():
    out = {}
    for pkg in TESTED:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def apply(*, attention_dispatch=True, draft_vocab=draft.DEFAULT_VOCAB, draft_prompt_ids=False, fused_capture=True,
          prefill_step=prefill.DEFAULT_STEP, assistant_gamma=None, force=False):
    """Swap the speedups in at runtime. Returns what was enabled. Nothing on disk is changed.
    draft_prompt_ids: MTP drafts may also pick the prompt's own ids above draft_vocab. Default off: +5-12% on DFlash
    drafts, but only -1.5 to +1.9% on MTP (results.md §18.2, under its +3% bar). Lossless either way.
    assistant_gamma: Gemma 4 `-assistant` drafting (optiq's loop, `optiq serve --drafter`, which hardcodes gamma=2).
    None (default): no change to optiq's loop (an earlier setting stays until remove()). An int: that draft length (on M1, E2B int4 was 1.3-11.4% faster at 1 than at 2).
    "auto": per-pass choice, opt-in only: on M1 it averaged level with gamma 2, below the best fixed gamma
    (research/gemma)."""
    if assistant_gamma is not None:
        assistant.check_gamma(assistant_gamma)              # before anything is swapped in
    found = installed_versions()
    mismatch = {p: (found[p], want) for p, want in TESTED.items() if found[p] != want}
    if mismatch and not force:
        warnings.warn(f"mlx_fastpath: untested versions {mismatch}; running stock. Use force=True to override.",
                      stacklevel=2)
        return {}
    done = {}
    if attention_dispatch:
        attention.enable(); done["attention_dispatch"] = list(attention.MODULES)
    if draft_vocab:
        draft.enable_reduced_vocab(draft_vocab, prompt_ids=draft_prompt_ids); done["draft_vocab"] = draft_vocab
        if draft_prompt_ids:
            done["draft_prompt_ids"] = True
        draft.enable_fast_mtp_drafter(draft_vocab); done["ngram_mtp_drafter"] = draft_vocab
    if fused_capture:
        draft.enable_fused_capture(); done["fused_capture"] = True
    if prefill_step:
        prefill.enable(prefill_step); done["prefill_step"] = prefill_step
    if assistant_gamma is not None:
        assistant.enable(assistant_gamma); done["assistant_gamma"] = assistant_gamma
    return done


def remove():
    attention.disable()
    draft.disable_reduced_vocab()
    draft.disable_fast_mtp_drafter()
    draft.disable_fused_capture()
    assistant.disable()
    prefill.disable()


def recommended(prompt_tokens):
    """generate() settings by context length, from the measured policy."""
    return {"depth": 2, "kv_bits": 4 if prompt_tokens > LONG_CONTEXT else None}


def generate(engine, prompt_ids, max_tokens=256, temperature=0.0, cache=None, **overrides):
    """optiq engine generate (MTP) with the recommended depth / KV mode for this prompt length.
    cache: a `PromptCache`; the prompt's longest saved prefix is reused and new checkpoints saved (stats.cached_tokens).
    With kv_bits the working copy is quantised after prefill, as without the cache; stored entries stay bf16."""
    kw = recommended(len(prompt_ids)) | overrides
    draft.set_prompt(prompt_ids)                 # used only when apply(draft_prompt_ids=True)
    try:
        if cache is None:
            return engine.generate("", prompt_ids=list(prompt_ids), max_tokens=max_tokens, temperature=temperature,
                                   depth=kw["depth"], kv_bits=kw["kv_bits"])
        if kw["depth"] > 0 and not engine.has_mtp:           # optiq raises this too, but only after the prefill
            raise RuntimeError(f"depth={kw['depth']} but the model has no MTP head")
        work, rest, seconds = prompt_cache.prepare(engine, prompt_ids, cache)
        stats = engine.generate("", prompt_ids=rest, max_tokens=max_tokens, temperature=temperature,
                                depth=kw["depth"], kv_bits=kw["kv_bits"], cache=work)
        stats.prompt_tokens = len(prompt_ids)
        stats.prefill_time_s += seconds
        stats.cached_tokens = cache.last["reused"]
        return stats
    finally:
        draft.set_prompt(None)


def generate_ngram(engine, prompt_ids, max_tokens=256, depth=2, num_draft=8, cache=None):
    """Greedy n-gram (prompt-lookup) + MTP speculation; best when the answer copies from the prompt
    (code edits 4.1x, copying 3.5x plain decoding). Measured only on prompts up to ~1.2k tokens so far.
    cache: a `PromptCache`, as in `generate` (drafts still look up the whole prompt).
    Returns the generated token ids."""
    from optiq.runtime import ngram_spec
    import mlx.core as mx
    drafter = ngram_spec.MtpDrafter(engine._model, depth=depth)
    eos = engine._eos_ids()
    ids = [int(t) for t in prompt_ids]
    work, rest = None, ids
    if cache is not None:
        work, rest, _ = prompt_cache.prepare(engine, ids, cache)
    out = []
    for t, _ in ngram_spec.ngram_generate_step(mx.array(rest), engine._model, prompt_cache=work,
                                               context_tokens=ids, max_tokens=max_tokens,
                                               num_draft_tokens=num_draft, mtp_drafter=drafter,
                                               persist_costs=False):
        t = int(t)
        if t in eos or len(out) >= max_tokens:
            break
        out.append(t)
    return out

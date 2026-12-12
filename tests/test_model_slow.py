"""Real model, opt-in (MLX_FASTPATH_SLOW=1; MLX_FASTPATH_MODEL picks the model, default Qwen3.5-9B-OptiQ-4bit):
with the speedups applied, the model answers a 4k-context task with ground truth, without loops, and never swaps.
Memory caps come from the model's size (real_model.caps). The speed floor applies only to models that declare one."""
import os
from pathlib import Path

import pytest

from real_model import LLM, caps, slow_enabled

MODEL = os.environ.get("MLX_FASTPATH_MODEL", str(LLM / "Qwen3.5-9B-OptiQ-4bit"))
SPEED_FLOOR_TOK_S = {"Qwen3.5-9B-OptiQ-4bit": 20.0}     # decode tok/s at 4k context, measured on M5
pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not slow_enabled() or not Path(MODEL).exists(),
                                 reason="opt-in: MLX_FASTPATH_SLOW=1 and the model on disk")]
CODES = ["KESTREL-4471", "MAGENTA-0928", "OBSIDIAN-3365"]


def test_fast_decode_is_fast_and_correct():
    import mlx_fastpath as fp
    mlx_limit, max_footprint, min_free = caps(MODEL)
    guard = fp.MemoryGuard(min_free_gb=min_free, max_footprint_gb=max_footprint).__enter__()  # never swap
    engine = fp.load(MODEL, memory_limit_gb=mlx_limit)
    assert fp.apply()
    try:
        tok = engine.tokenizer
        filler = (Path(__file__).resolve().parent.parent / "research/kmic68/research/261118-transferable-ideas/report.md").read_text()
        body = tok.encode(filler * 4)[:4000]
        for i, (frac, code) in enumerate(zip((0.1, 0.5, 0.9), CODES)):
            at = int(len(body) * frac)
            body[at:at] = tok.encode(f"\n\nThe secret code number {i + 1} is {code}.\n\n")
        text = tok.decode(body) + "\n\nList the three secret codes in the document exactly, then summarize it in 3 bullets."
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False))
        st = fp.generate(engine, ids, max_tokens=160)
    finally:
        fp.remove()
    import mlx.core as mx
    print(f"\n[slow] {Path(MODEL).name}: {st.generated_tokens} tokens at {st.decode_tok_s:.2f} tok/s, accept "
          f"{st.acceptance_rate:.2f}, MLX peak {mx.get_peak_memory() / 2**30:.2f} GB (cap {mlx_limit}), codes "
          f"{sum(c in st.text for c in CODES)}/3, {guard.report()}")
    assert guard.report()["swap_growth_gb"] <= 0.0625, "swap grew"
    assert all(c in st.text for c in CODES), st.text[:400]
    gen = tok.encode(st.text)
    grams = [tuple(gen[i:i + 4]) for i in range(len(gen) - 3)]
    assert len(grams) > 0 and len(set(grams)) / len(grams) > 0.9, "looping output"
    floor = SPEED_FLOOR_TOK_S.get(Path(MODEL).name)
    if floor is not None:
        assert st.decode_tok_s >= floor, st.decode_tok_s


def test_prompt_cache_answers_a_repeated_long_prompt_at_once():
    """A repeated 16k prompt is taken from the PromptCache (from the end of the last turn: only the generation prompt is
    prefilled again, under 1 s) and gives the same text as the first cached run (cached vs cached: against the uncached
    run the text can split at bf16 near-ties, measured in research/prompt_cache); the cache stays within its budget and
    nothing swaps."""
    import mlx_fastpath as fp
    mlx_limit, max_footprint, min_free = caps(MODEL)
    budget = 1 << 30
    guard = fp.MemoryGuard(min_free_gb=min_free + 1, max_footprint_gb=max_footprint + 1).__enter__()  # + the cache
    try:
        engine = fp.load(MODEL, memory_limit_gb=mlx_limit + 1)
        assert fp.apply()
        tok = engine.tokenizer
        filler = (Path(__file__).resolve().parent.parent / "research/kmic68/research/261118-transferable-ideas/report.md").read_text()
        body = tok.decode(tok.encode(filler * 16)[:16000])
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": body + "\n\nSummarize this in 3 bullets."}],
                                                 tokenize=False, add_generation_prompt=True, enable_thinking=False))
        pc = fp.PromptCache(max_bytes=budget)
        first = fp.generate(engine, ids, max_tokens=64, cache=pc)
        again = fp.generate(engine, ids, max_tokens=64, cache=pc)
    finally:
        fp.remove()
        guard.__exit__(None, None, None)
    print(f"\n[slow] {Path(MODEL).name}: prefill {first.prefill_time_s:.2f} s -> {again.prefill_time_s:.3f} s, "
          f"cache {pc.nbytes / 2**20:.0f} MB in {len(pc)} entries, {guard.report()}")
    assert guard.report()["swap_growth_gb"] <= 0.0625, "swap grew"
    assert 0 < len(ids) - again.cached_tokens < pc.min_tokens
    assert again.text == first.text and len(set(first.text.split())) > 10
    assert again.prefill_time_s < 1.0 < first.prefill_time_s
    assert 0 < pc.nbytes <= budget

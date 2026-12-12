"""PromptCache: a repeated or extended prompt prefills only its new tokens, gives the same greedy tokens as no cache,
evicts the least recently used entry, and keeps stored states plus the working copy within the byte budget.
Tiny random Qwen3.5 (GDN layers that can't be trimmed + attention layers) inside a real optiq engine.
Plain decoding (depth 0): the tiny model has no MTP head; one test stands in a drafting head to make the MTP loop
reject drafts, and the MTP path is also checked on a real model (research/prompt_cache/check.py)."""
import types

import mlx.core as mx
import pytest
from mlx.utils import tree_map
from mlx_lm.models import qwen3, qwen3_5
from optiq.runtime.engine import OptiqEngine

import mlx_fastpath as fp

TEXT = dict(model_type="qwen3_5_text", hidden_size=128, intermediate_size=256, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=64, vocab_size=300,
            linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=32, linear_value_head_dim=32,
            full_attention_interval=4, tie_word_embeddings=False,
            rope_parameters={"type": "default", "mrope_section": [2, 2, 0], "rope_theta": 10000,
                             "partial_rotary_factor": 0.25})
EOT = 299                                     # end-of-turn id of the stand-in tokenizer
N_NEW = 16


def prompt(seed, n):
    """n ids with no end-of-turn token in them."""
    return [(seed * 131 + i * 37) % 290 + 1 for i in range(n)]


def make_engine(seed):
    mx.random.seed(seed)
    m = qwen3_5.Model(qwen3_5.ModelArgs(model_type="qwen3_5", text_config=TEXT))
    m.update(tree_map(lambda p: p * 4 if p.ndim == 2 else p, m.parameters()))   # sharper logits than the init
    mx.eval(m.parameters())
    tok = types.SimpleNamespace(eos_token_id=None, eos_token_ids=[EOT], decode=lambda ids: " ".join(map(str, ids)))
    eng = OptiqEngine.__new__(OptiqEngine)
    eng._init_from_runtime(types.SimpleNamespace(model=m, tokenizer=tok), "tiny")
    return eng


def make_dense_engine():
    mx.random.seed(3)
    m = qwen3.Model(qwen3.ModelArgs(model_type="qwen3", hidden_size=128, num_hidden_layers=2, intermediate_size=256,
                                    num_attention_heads=4, num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6,
                                    vocab_size=300, max_position_embeddings=4096, rope_theta=10000.0,
                                    tie_word_embeddings=False))
    m.update(tree_map(lambda p: p * 4 if p.ndim == 2 else p, m.parameters()))
    mx.eval(m.parameters())
    tok = types.SimpleNamespace(eos_token_id=None, eos_token_ids=[EOT], decode=lambda ids: " ".join(map(str, ids)))
    eng = OptiqEngine.__new__(OptiqEngine)
    eng._init_from_runtime(types.SimpleNamespace(model=m, tokenizer=tok), "tiny-dense")
    return eng


@pytest.fixture(scope="module")
def engine():
    return make_engine(0)


def run(engine, ids, cache=None, **kw):
    return fp.generate(engine, ids, max_tokens=N_NEW, depth=0, cache=cache, **kw).text


def plain(engine, ids, **kw):
    """Reference without a cache; a real continuation, so 'same tokens' below is not trivially true."""
    text = run(engine, ids, **kw)
    assert len(set(text.split())) > 3
    return text


def entry_bytes(engine, n):
    """Bytes of one saved state after n - 1 tokens."""
    pc = fp.PromptCache(max_bytes=10 << 30)
    run(engine, prompt(99, n), pc)
    assert len(pc) == 1
    return pc.nbytes


def test_repeated_prompt_prefills_one_token_and_gives_the_same_tokens(engine):
    ids = prompt(1, 200)
    want = plain(engine, ids)
    pc = fp.PromptCache()
    assert run(engine, ids, pc) == want
    assert pc.last == {"reused": 0, "prefilled": 200}
    st = fp.generate(engine, ids, max_tokens=N_NEW, depth=0, cache=pc)
    assert st.text == want
    assert pc.last == {"reused": 199, "prefilled": 1}
    assert (st.cached_tokens, st.prompt_tokens) == (199, 200)


def test_follow_up_turn_prefills_only_the_new_tokens(engine):
    first = prompt(2, 150)
    pc = fp.PromptCache()
    run(engine, first, pc)
    longer = first + prompt(3, 80)
    assert run(engine, longer, pc) == plain(engine, longer)
    assert pc.last == {"reused": 149, "prefilled": 81}


def test_follow_up_that_replays_the_answer_differently_reuses_the_conversation(engine):
    opening = [7, 8]                                                     # generation prompt, dropped on replay
    talk = prompt(14, 100) + [EOT] + prompt(15, 80) + [EOT]
    pc = fp.PromptCache()
    run(engine, talk + opening, pc)
    follow = talk + prompt(16, 30) + [EOT] + prompt(17, 20) + [EOT] + opening
    assert run(engine, follow, pc) == plain(engine, follow)
    assert pc.last == {"reused": len(talk), "prefilled": len(follow) - len(talk)}


def test_new_conversation_reuses_the_saved_system_turn(engine):
    system, opening = prompt(4, 120) + [EOT], [7, 8]
    pc = fp.PromptCache()
    run(engine, system + prompt(5, 90) + [EOT] + opening, pc)            # system turn, user turn, generation prompt
    other = system + prompt(6, 70) + [EOT] + opening
    assert run(engine, other, pc) == plain(engine, other)
    assert pc.last == {"reused": len(system), "prefilled": len(other) - len(system)}


def test_checkpoint_adding_fewer_than_min_tokens_is_not_saved(engine):
    talk = prompt(18, 100) + [EOT]
    pc = fp.PromptCache(min_tokens=64)
    run(engine, talk + prompt(19, 10), pc)                              # end of turn at 101, then only 9 more
    assert len(pc) == 1
    run(engine, prompt(20, 40), pc)                                     # 39 tokens: below min_tokens
    assert len(pc) == 1


def test_least_recently_used_entry_is_evicted_first(engine):
    a, b, c = prompt(21, 100), prompt(22, 100), prompt(23, 100)
    pc = fp.PromptCache(max_entries=2)
    run(engine, a, pc)
    run(engine, b, pc)
    run(engine, a, pc)                                                  # a is now the most recently used
    run(engine, c, pc)                                                  # evicts b, not a
    run(engine, a, pc)
    assert pc.last["reused"] == 99
    run(engine, b, pc)
    assert pc.last["reused"] == 0


def test_stored_states_and_working_copy_stay_within_the_budget(engine):
    entry = entry_bytes(engine, 100)
    budget = 3 * entry + entry // 2                                      # room for 2 entries next to a live copy
    pc = fp.PromptCache(max_bytes=budget)
    seeds = range(10, 16)
    assert len(seeds) > 3
    for s in seeds:
        run(engine, prompt(s, 100), pc)
        assert pc.nbytes + entry <= budget
    assert len(pc) < len(seeds)                                          # older entries were evicted
    run(engine, prompt(seeds[-1], 100), pc)
    assert pc.last["reused"] == 99                                       # the newest one is kept


def test_fetched_copy_counts_against_the_budget(engine):
    big, small = entry_bytes(engine, 400), entry_bytes(engine, 100)     # KV grows in 256-token steps
    budget = big + 2 * small                                             # small fits next to big and its own copy
    assert 2 * big + small > budget                                      # but big's copy does not fit next to both
    pc = fp.PromptCache(max_bytes=budget)
    run(engine, prompt(24, 400), pc)
    run(engine, prompt(25, 100), pc)
    assert len(pc) == 2
    run(engine, prompt(24, 400), pc)                                     # exact repeat: no checkpoint to save
    assert pc.last["reused"] == 399
    assert pc.nbytes + big <= budget and len(pc) == 1


def test_growing_working_copy_evicts_even_without_a_new_checkpoint(engine):
    stored, grown = entry_bytes(engine, 250), entry_bytes(engine, 290)   # 249 and 289 tokens: two KV steps
    budget = stored + (3 * grown) // 4             # the grown copy (~505 of 512 KV rows) fits, but not next to a's entry
    assert 2 * stored <= budget                                          # a's own save fits
    pc = fp.PromptCache(max_bytes=budget)
    a = prompt(33, 250)
    run(engine, a, pc)
    run(engine, a + prompt(34, 40), pc)                                  # 40 new tokens: below min_tokens, no save
    assert pc.last["reused"] == 249
    assert len(pc) == 0 and pc.nbytes == 0


def test_budget_holds_between_prefill_chunks(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    from mlx_fastpath.prompt_cache import cache_bytes
    stored, grown = entry_bytes(engine, 250), entry_bytes(engine, 600)
    budget = stored + (3 * grown) // 4
    assert 2 * stored <= budget < stored + grown
    pc = fp.PromptCache(max_bytes=budget)
    a = prompt(37, 250)
    run(engine, a, pc)
    monkeypatch.setitem(pf._state, "step", 64)                          # many chunks
    seen, inner = [], engine._inner
    def spy(x, cache=None):                                             # before each chunk: stored + live so far
        seen.append(pc.nbytes + cache_bytes(cache))
        return inner(x, cache=cache)
    monkeypatch.setattr(engine, "_inner", spy)
    run(engine, a + prompt(38, 350), pc)
    assert len(seen) > 3
    assert max(seen) <= budget


def test_attention_only_model_reuses_a_longer_prompt_cut_back():
    dense = make_dense_engine()
    system, opening = prompt(39, 120) + [EOT], [7, 8]
    pc = fp.PromptCache()
    run(dense, system + prompt(40, 90) + [EOT] + opening, pc)
    assert len(pc) == 1                                                  # one entry per prompt
    other = system + prompt(41, 70) + [EOT] + opening
    assert run(dense, other, pc) == plain(dense, other)
    assert pc.last["reused"] == len(system)                             # the longer entry, trimmed to the shared part
    assert run(dense, other, pc) == plain(dense, other)
    assert pc.last == {"reused": len(other) - 1, "prefilled": 1}
    shorter = other[:150]                                                # all but its last token is inside an entry
    assert run(dense, shorter, pc) == plain(dense, shorter)
    assert pc.last == {"reused": 149, "prefilled": 1}


def test_refused_entry_still_evicts_to_make_room_for_the_working_copy(engine):
    small, large = entry_bytes(engine, 100), entry_bytes(engine, 300)
    budget = 2 * small + small // 2
    assert 2 * large > budget and small + large > budget
    pc = fp.PromptCache(max_bytes=budget)
    run(engine, prompt(26, 100), pc)
    assert len(pc) == 1
    run(engine, prompt(27, 300), pc)                                     # its state can't be stored next to its copy
    assert len(pc) == 0 and pc.nbytes == 0


def test_state_larger_than_the_budget_is_not_saved(engine):
    ids = prompt(8, 100)
    pc = fp.PromptCache(max_bytes=1 << 10)
    assert run(engine, ids, pc) == plain(engine, ids)
    assert len(pc) == 0 and pc.nbytes == 0


def test_entries_are_kept_apart_per_model(engine):
    other = make_engine(1)
    ids = prompt(28, 150)
    pc = fp.PromptCache()
    run(engine, ids, pc)
    assert run(other, ids, pc) == plain(other, ids)
    assert pc.last["reused"] == 0


def test_a_new_model_with_a_freed_models_id_starts_empty(engine, monkeypatch):
    import mlx_fastpath.prompt_cache as pcm
    other = make_engine(2)
    monkeypatch.setattr(pcm, "id", lambda obj: 7, raising=False)        # both models get the same id, as after a free
    ids = prompt(35, 150)
    pc = fp.PromptCache()
    run(engine, ids, pc)
    assert run(other, ids, pc) == plain(other, ids)
    assert pc.last["reused"] == 0


def test_kv_bits_reaches_the_engine_on_the_cached_path(engine, monkeypatch):
    import optiq.runtime.engine as oe
    seen, orig = [], oe._maybe_quantize_kv
    monkeypatch.setattr(oe, "_maybe_quantize_kv", lambda c, bits, gs: (seen.append(bits), orig(c, bits, gs)))
    run(engine, prompt(36, 150), fp.PromptCache(), kv_bits=4)
    assert seen == [4]


def test_quantised_kv_gives_the_uncached_tokens_and_stores_bf16(engine):
    from mlx_lm.models.cache import QuantizedKVCache
    ids = prompt(11, 300)
    want = plain(engine, ids, kv_bits=4)
    pc = fp.PromptCache()
    assert run(engine, ids, pc, kv_bits=4) == want
    assert not any(isinstance(c, QuantizedKVCache) for c in pc.fetch(pc.key(engine._model), ids[:-1])[0])
    assert run(engine, ids, pc, kv_bits=4) == want
    longer = ids + prompt(29, 100)                                       # a long tail, prefilled in bf16 as uncached
    assert run(engine, longer, pc, kv_bits=4) == plain(engine, longer, kv_bits=4)
    assert pc.last["reused"] == 299


def test_ngram_generation_reuses_the_cache(engine):
    ids = prompt(12, 160) + prompt(12, 40)                               # repeats, so the n-gram index drafts
    want = fp.generate_ngram(engine, ids, max_tokens=N_NEW)
    assert len(set(want)) > 3
    pc = fp.PromptCache()
    run(engine, ids, pc, kv_bits=4)                                     # saved by a 4-bit generate call
    assert fp.generate_ngram(engine, ids, max_tokens=N_NEW, cache=pc) == want
    assert pc.last == {"reused": len(ids) - 1, "prefilled": 1}


def test_end_of_turn_rule_matches_optiqs_server():
    from optiq.serve import _first_message_end
    from mlx_fastpath.prompt_cache import first_turn_end
    tok = types.SimpleNamespace(eos_token_ids=[EOT])
    cases = [[1, 2, 3], [1, EOT, 2, EOT], [EOT, 5], prompt(30, 50) + [EOT] + prompt(31, 9)]
    assert len(cases) > 1
    for ids in cases:
        assert first_turn_end({EOT}, ids) == _first_message_end(tok, ids)


def test_depth_without_an_mtp_head_fails_before_any_prefill(engine):
    pc = fp.PromptCache()
    with pytest.raises(RuntimeError, match="MTP"):
        fp.generate(engine, prompt(32, 200), max_tokens=4, depth=2, cache=pc)
    assert len(pc) == 0


def tiny_state(eng):
    """A small real cache state (one token) to store under arbitrary token lists."""
    from mlx_lm.models.cache import make_prompt_cache
    c = make_prompt_cache(eng._model)
    eng._inner(mx.array([[1]]), cache=c)
    mx.eval([x.state for x in c])
    return c


@pytest.fixture(scope="module")
def dense():
    return make_dense_engine()


@pytest.mark.parametrize("which, reused", [("engine", 0), ("dense", 20)])
def test_lookup_of_a_new_prompt_does_not_slow_down_with_long_stored_prompts(which, reused, request):
    import time
    eng = request.getfixturevalue(which)
    pc = fp.PromptCache(max_bytes=10 << 30)
    key, st = pc.key(eng._model), tiny_state(eng)
    head, body = prompt(50, 20), prompt(51, 256_000)
    for ids in (head + [7] + body[:64_000] + [1, 2, 3], head + [7] + body, head + [7] + body[:-5]):
        assert pc.save(key, ids, st, 0)
    t0 = time.perf_counter()
    cache, covered = pc.fetch(key, head + [8] + body[:4000])            # leaves the stored prompts at token 20
    assert time.perf_counter() - t0 < 0.5                                # mlx-lm's own search: tens of s here
    assert covered == reused                                             # hybrid: no usable entry; dense: cut back to 20


@pytest.mark.parametrize("which", ["engine", "dense"])
def test_lookup_reuses_as_much_as_mlx_lms_own_lookup(which, request):
    import random
    from mlx_lm.models.cache import LRUPromptCache
    eng = request.getfixturevalue(which)
    st, rnd, cases = tiny_state(eng), random.Random(0), 0
    for _ in range(300):
        pc = fp.PromptCache(max_bytes=10 << 30, max_entries=100)
        key = pc.key(eng._model)
        for _ in range(rnd.randint(1, 6)):
            pc.save(key, [rnd.randint(1, 4) for _ in range(rnd.randint(2, 9))], st, 0)   # 1-token prefixes: next test
        q = [rnd.randint(1, 4) for _ in range(rnd.randint(1, 9))]
        _, rest = LRUPromptCache.fetch_nearest_cache(pc._lru, key, q + [0])   # mlx-lm, for the whole prompt
        assert pc.fetch(key, q)[1] == len(q) + 1 - len(rest)                  # ours gets all but the last token
        cases += 1
    assert cases == 300


def test_a_saved_one_token_prefix_is_reused(engine):
    pc = fp.PromptCache(min_tokens=1)
    key = pc.key(engine._model)
    pc.save(key, [5], tiny_state(engine), 0)
    assert pc.fetch(key, [5, 6, 7])[1] == 1


class _NoWalk(dict):
    """A trie node that fails the test if a lookup looks at its children."""
    def items(self):
        raise AssertionError("lookup walked below the point where the prompt leaves the trie")
    def __iter__(self):
        raise AssertionError("lookup walked below the point where the prompt leaves the trie")


def test_hybrid_lookup_never_looks_below_where_the_prompt_leaves_the_trie(engine):
    pc = fp.PromptCache()
    key, st = pc.key(engine._model), tiny_state(engine)
    head = prompt(52, 20)
    assert pc.save(key, head + [7] + prompt(53, 300), st, 0)
    parent = pc._lru._trie._trie[key]
    for t in head:
        parent = parent[t]
    parent[7] = _NoWalk(parent[7])                                       # the stored prompt's branch after the split
    assert pc.fetch(key, head + [8] + prompt(54, 50)) == (None, 0)


def test_checkpoint_on_the_snapshot_grid_keeps_the_min_tokens_gap_to_the_next_checkpoint(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    pc = fp.PromptCache(snapshot_every=64)
    run(engine, prompt(57, 160), pc)                                     # 64, 128, then n - 1 = 159: 31 tokens on
    assert len(pc) == 2                                                  # full entry at 128, snapshot at 64
    run(engine, prompt(57, 160), pc)
    assert pc.last["reused"] == 128


def test_reused_turn_end_sets_the_min_tokens_gap_to_the_next_checkpoint(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    talk, opening = prompt(55, 127) + [EOT], [7, 8]                     # turn end at 128 = two blocks of 64
    pc = fp.PromptCache()
    run(engine, talk + opening, pc)
    assert len(pc) == 1
    run(engine, talk + prompt(56, 30) + [EOT] + opening, pc)             # its turn end adds 31 < min_tokens
    assert pc.last["reused"] == len(talk)
    assert len(pc) == 1


def test_eviction_keeps_mlxs_buffer_pool_while_it_is_within_the_budget(engine):
    pc = fp.PromptCache()
    run(engine, prompt(45, 100), pc)
    assert len(pc) == 1
    a = mx.zeros((1 << 20,))
    mx.eval(a)
    del a                                                                # 4 MB back into MLX's buffer pool
    pool = mx.get_cache_memory()
    assert 0 < pool <= pc.max_bytes
    pc.fit(pc.max_bytes)                                                 # a working copy the size of the budget
    assert len(pc) == 0
    assert mx.get_cache_memory() >= pool


def test_eviction_empties_mlxs_buffer_pool_when_it_outgrows_the_budget(engine):
    entry = entry_bytes(engine, 100)
    pc = fp.PromptCache(max_bytes=3 * entry)
    run(engine, prompt(46, 100), pc)
    assert len(pc) == 1
    a = mx.zeros((4 * pc.max_bytes // 4 + 1,))
    mx.eval(a)
    del a
    assert mx.get_cache_memory() > pc.max_bytes
    pc.fit(pc.max_bytes)
    assert len(pc) == 0
    assert mx.get_cache_memory() <= pc.max_bytes


def test_of_several_longer_entries_the_nearest_is_cut_back(dense):
    from mlx_fastpath.prompt_cache import cache_bytes
    system, opening = prompt(47, 120) + [EOT], [7, 8]
    big_ids, small_ids = system + prompt(48, 600) + [EOT] + opening, system + prompt(49, 100) + [EOT] + opening

    def state(ids):                                                      # each built on its own, full size
        own = fp.PromptCache()
        run(dense, ids, own)
        return own.fetch(own.key(dense._model), ids[:-1])[0]
    big, small = state(big_ids), state(small_ids)
    pc = fp.PromptCache()
    key = pc.key(dense._model)
    assert pc.save(key, big_ids[:-1], big, 0)                            # the larger one first: a walk down the
    assert pc.save(key, small_ids[:-1], small, 0)                        # first branch would take it
    assert len(pc) == 2 and cache_bytes(big) > 2 * cache_bytes(small)
    cache, covered = pc.fetch(key, system + prompt(50, 30))
    assert covered == len(system)
    assert cache_bytes(cache) == cache_bytes(small)


def gdn_bytes(eng, n):
    """Bytes of the layers that can't be trimmed (GDN state) after n - 1 tokens: one snapshot."""
    pc = fp.PromptCache(max_bytes=10 << 30)
    ids = prompt(99, n)
    run(eng, ids, pc)
    cache, _ = pc.fetch(pc.key(eng._model), ids[:-1])
    return sum(c.nbytes for c in cache if not c.is_trimmable())


def test_new_question_on_the_same_document_reuses_it_from_the_last_snapshot(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    doc, opening = prompt(61, 300), [7, 8]
    pc = fp.PromptCache(snapshot_every=64)
    run(engine, doc + prompt(62, 20) + [EOT] + opening, pc)              # snapshots at 64, 128, 192, 256
    other = doc + prompt(63, 25) + [EOT] + opening
    assert run(engine, other, pc) == plain(engine, other)                # GDN snapshot + the stored prompt's KV cut back
    assert pc.last == {"reused": 256, "prefilled": len(other) - 256}


def test_third_question_on_a_document_reuses_it_up_to_where_the_second_left_the_first(engine):
    doc, opening = prompt(64, 600), [7, 8]
    pc = fp.PromptCache()
    run(engine, doc + prompt(65, 100) + [EOT] + opening, pc)
    run(engine, doc + prompt(66, 100) + [EOT] + opening, pc)             # leaves the first at 600: a snapshot there,
    assert len(pc) == 3                                                  # owned by its turn end at 701
    third = doc + prompt(67, 100) + [EOT] + opening
    assert run(engine, third, pc) == plain(engine, third)
    assert pc.last["reused"] == len(doc)


@pytest.mark.parametrize("shared, reused", [(511, 0), (512, 512)])
def test_checkpoint_where_a_prompt_leaves_a_stored_one_needs_512_tokens_past_the_reused_part(engine, shared, reused):
    doc, opening = prompt(68, shared), [7, 8]
    pc = fp.PromptCache()
    run(engine, doc + prompt(69, 20) + [EOT] + opening, pc)
    run(engine, doc + prompt(70, 20) + [EOT] + opening, pc)
    run(engine, doc + prompt(71, 20) + [EOT] + opening, pc)
    assert pc.last["reused"] == reused


def test_snapshots_count_in_the_stored_bytes(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    full, snap = entry_bytes(engine, 330), gdn_bytes(engine, 330)
    pc = fp.PromptCache(snapshot_every=64)
    run(engine, prompt(72, 330), pc)                                     # full entry at 320, snapshots at 64 ... 256
    assert len(pc) == 5
    assert pc.nbytes == full + 4 * snap


def test_snapshots_are_evicted_before_the_prompt_they_belong_to(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    full, snap = entry_bytes(engine, 330), gdn_bytes(engine, 330)
    pc = fp.PromptCache(snapshot_every=64, max_entries=6)
    a = prompt(73, 330)
    run(engine, a, pc)                                                   # 5 entries
    run(engine, prompt(74, 330), pc)                                     # 5 more: a's 4 snapshots make room
    assert len(pc) == 6 and pc.nbytes == 2 * full + 4 * snap
    run(engine, a, pc)
    assert pc.last["reused"] == 320                                      # its full entry is kept


def test_snapshot_that_does_not_fit_next_to_its_prompt_is_not_stored(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    full, snap = entry_bytes(engine, 330), gdn_bytes(engine, 330)
    pc = fp.PromptCache(snapshot_every=64, max_bytes=2 * full + snap // 2)   # entry + working copy, half a snapshot
    a = prompt(78, 330)
    run(engine, a, pc)
    assert len(pc) == 1
    run(engine, a, pc)
    assert pc.last["reused"] == 320                                      # its full entry is kept


def test_entry_saved_again_at_the_same_tokens_replaces_the_old_one(engine):
    pc = fp.PromptCache()
    key, st = pc.key(engine._model), tiny_state(engine)
    ids = prompt(79, 100)
    assert pc.save(key, ids, st, 0) and pc.save(key, ids, st, 0)
    assert len(pc) == 1 and pc.nbytes == sum(c.nbytes for c in st)


def test_new_chat_prompt_costs_at_most_one_model_pass_more_than_its_prefill_blocks(engine, monkeypatch):
    import math
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    ids = prompt(76, 150) + [EOT] + [7, 8]                               # 153 tokens: 3 blocks of 64
    calls, inner = [], engine._inner
    def spy(x, cache=None, **kw):
        calls.append(x)
        return inner(x, cache=cache, **kw)
    monkeypatch.setattr(engine, "_inner", spy)
    fp.generate(engine, ids, max_tokens=1, depth=0, cache=fp.PromptCache())   # one token: no decode pass
    assert len(calls) <= math.ceil(len(ids) / 64) + 1


def test_ngram_generation_with_a_several_token_tail_gives_the_uncached_tokens(engine):
    talk, opening = prompt(77, 160) + prompt(77, 40) + [EOT], [7, 8]     # repeats, so the n-gram index drafts
    ids = talk + opening
    want = fp.generate_ngram(engine, ids, max_tokens=N_NEW)
    assert len(set(want)) > 3
    pc = fp.PromptCache()
    assert fp.generate_ngram(engine, ids, max_tokens=N_NEW, cache=pc) == want    # cache stops at the turn end
    assert fp.generate_ngram(engine, ids, max_tokens=N_NEW, cache=pc) == want
    assert pc.last == {"reused": len(talk), "prefilled": len(opening)}


def test_prefill_after_a_reused_prefix_runs_on_the_block_grid(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    a = prompt(80, 150)
    pc = fp.PromptCache()
    run(engine, a, pc)                                                   # stored at 149, off the grid
    calls, inner = [], engine._inner
    def spy(x, cache=None, **kw):
        calls.append(x.shape[1])
        return inner(x, cache=cache, **kw)
    monkeypatch.setattr(engine, "_inner", spy)
    fp.generate(engine, a + prompt(81, 200), max_tokens=1, depth=0, cache=pc)   # 350 tokens, resumes at 149
    assert pc.last["reused"] == 149
    ends = [149 + sum(calls[:i + 1]) for i in range(len(calls))]
    assert ends[-1] == 350 and len(ends) > 3
    assert all(e % 64 == 0 for e in ends[:-2])                           # all but the checkpoint at 349 and the tail


def test_replacing_a_prompts_entry_drops_its_snapshots(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    pc = fp.PromptCache(snapshot_every=64)
    a = prompt(82, 330)
    run(engine, a, pc)                                                   # full entry at 320, 4 snapshots
    assert len(pc) == 5
    key = pc.key(engine._model)
    assert pc.save(key, a[:320], tiny_state(engine), 0)                  # another state under the same tokens
    assert len(pc) == 1                                                  # the snapshots belonged to the old one


def test_snapshots_waiting_for_their_prompt_count_in_the_budget_during_prefill(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    from mlx_fastpath.prompt_cache import cache_bytes
    monkeypatch.setitem(pf._state, "step", 64)
    big, snap = entry_bytes(engine, 600), gdn_bytes(engine, 600)
    budget = 2 * big                                                     # the 600-token entry fits next to its copy
    pc = fp.PromptCache(snapshot_every=64, max_bytes=budget)
    run(engine, prompt(83, 600), pc)
    assert len(pc) == 1
    seen, inner, pos = [], engine._inner, [0]
    def spy(x, cache=None, **kw):                                        # before each chunk: stored + live + snapshots
        seen.append(pc.nbytes + cache_bytes(cache) + sum(c.nbytes for _, l in pc._pending for _, c in l))
        pos[0] += x.shape[1]
        return inner(x, cache=cache, **kw)
    monkeypatch.setattr(engine, "_inner", spy)
    fp.generate(engine, prompt(84, 500), max_tokens=1, depth=0, cache=pc)   # full entry at 448, snapshots 64 ... 384
    assert len(seen) > 3
    assert max(seen[:-1]) <= budget                                      # the last call is the engine's tail


def test_snapshots_are_not_stored_when_only_one_entry_is_allowed(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    pc = fp.PromptCache(snapshot_every=64, max_entries=1)
    a = prompt(85, 330)
    assert run(engine, a, pc) == plain(engine, a)
    assert len(pc) == 1
    run(engine, a, pc)
    assert pc.last["reused"] == 320


def test_tail_growth_estimate_matches_how_the_kv_cache_grows(dense):
    import copy as cp
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_fastpath.prompt_cache import _tail_bytes, cache_bytes
    cases = [(100, None, 10), (250, None, 41), (600, 256, 30), (600, 300, 30), (600, 512, 300)]   # (prefill, cut to, r)
    assert len(cases) > 1
    for n, cut, r in cases:
        c = make_prompt_cache(dense._model)
        dense._inner(mx.array([prompt(86, n)]), cache=c)
        mx.eval([x.state for x in c])
        if cut is not None:
            c = cp.deepcopy(c)
            for x in c:
                x.trim(n - cut)
        before, want = cache_bytes(c), _tail_bytes(c, r)
        dense._inner(mx.array([prompt(87, r)]), cache=c)
        mx.eval([x.state for x in c])
        assert cache_bytes(c) - before == want, (n, cut, r)


def test_new_chat_prompt_costs_one_model_pass_more_per_turn_end_off_the_block_grid(engine, monkeypatch):
    import math
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    ids = prompt(88, 100) + [EOT] + prompt(89, 150) + [EOT] + [7, 8]   # turn ends at 101 and 252, 254 tokens
    calls, inner = [], engine._inner
    def spy(x, cache=None, **kw):
        calls.append(x)
        return inner(x, cache=cache, **kw)
    monkeypatch.setattr(engine, "_inner", spy)
    fp.generate(engine, ids, max_tokens=1, depth=0, cache=fp.PromptCache())
    assert len(calls) <= math.ceil(len(ids) / 64) + 2


def test_extending_a_stored_prompt_does_not_evict_another_entry(dense):
    a, b = prompt(90, 100), prompt(91, 100)
    pc = fp.PromptCache(max_entries=2)
    run(dense, a, pc)
    run(dense, b, pc)
    run(dense, a, pc)                                                    # b is now the least recently used
    run(dense, a + prompt(92, 80), pc)                                   # replaces a's entry: still 2 entries
    run(dense, b, pc)
    assert pc.last["reused"] == 99


def test_snapshot_that_cannot_be_restored_falls_back_to_a_shorter_entry(engine):
    from mlx_lm.models.cache import make_prompt_cache
    pc = fp.PromptCache(max_bytes=10 << 30)
    key, ids = pc.key(engine._model), prompt(93, 300)
    c = make_prompt_cache(engine._model)
    engine._inner(mx.array([ids[:100]]), cache=c)
    mx.eval([x.state for x in c])
    assert pc.save(key, ids[:100], c, 0)
    engine._inner(mx.array([ids[100:200]]), cache=c)
    mx.eval([x.state for x in c])
    gdn = [(i, x) for i, x in enumerate(c) if not x.is_trimmable()]
    assert len(gdn) > 1
    engine._inner(mx.array([ids[200:300]]), cache=c)
    mx.eval([x.state for x in c])
    owner = pc._store(key, ids[:300], c, 0)
    pc._store_snapshot(key, ids[:200], gdn[1:], owner, ids[:300], 0)    # misses a layer the owner can't cut back
    assert len(pc) == 3
    assert pc.fetch(key, ids[:250])[1] == 100


def test_restoring_a_snapshot_keeps_its_prompt_from_being_evicted_next(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    pc = fp.PromptCache(snapshot_every=64, max_entries=10)
    a = prompt(94, 330)
    run(engine, a, pc)                                                   # 5 entries: snapshots 64 ... 256, full at 320
    run(engine, prompt(95, 330), pc)                                     # 5 more
    run(engine, a[:200] + prompt(96, 30), pc)                            # restores a's snapshot at 192, stores nothing
    assert pc.last["reused"] == 192 and len(pc) == 10
    run(engine, prompt(97, 330), pc)                                     # 5 more: 5 older entries go
    run(engine, a, pc)
    assert pc.last["reused"] == 320


def test_snapshots_that_do_not_all_fit_keep_the_latest(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    full, snap = entry_bytes(engine, 330), gdn_bytes(engine, 330)
    pc = fp.PromptCache(snapshot_every=64, max_bytes=2 * full + 2 * snap + snap // 2)   # room for 2 of the 4
    doc = prompt(98, 300)
    run(engine, doc + prompt(99, 30), pc)
    assert len(pc) == 3
    other = doc + prompt(100, 30)
    assert run(engine, other, pc) == plain(engine, other)
    assert pc.last["reused"] == 256


@pytest.mark.parametrize("bad", [dict(snapshot_every=0), dict(min_tokens=0), dict(max_entries=0)])
def test_settings_that_cannot_work_are_refused(bad):
    with pytest.raises(ValueError):
        fp.PromptCache(**bad)


@pytest.mark.parametrize("snapshots", [2, 0.5])                    # room for two waiting snapshots / for none
def test_pending_snapshots_stay_within_the_budget_when_nothing_stored_can_be_evicted(engine, monkeypatch, snapshots):
    import mlx_fastpath.prefill as pf
    from mlx_fastpath.prompt_cache import cache_bytes
    monkeypatch.setitem(pf._state, "step", 64)
    big, snap = entry_bytes(engine, 600), gdn_bytes(engine, 600)
    budget = big + int(snapshots * snap)                                 # the working copy and that many snapshots
    pc = fp.PromptCache(snapshot_every=64, max_bytes=budget)
    seen, inner = [], engine._inner
    def spy(x, cache=None, **kw):
        seen.append(pc.nbytes + cache_bytes(cache) + sum(c.nbytes for _, layers in pc._pending for _, c in layers))
        return inner(x, cache=cache, **kw)
    monkeypatch.setattr(engine, "_inner", spy)
    fp.generate(engine, prompt(101, 650), max_tokens=1, depth=0, cache=pc)   # 9 on the way, 576 at full KV size
    assert len(seen) > 3
    assert max(seen) <= budget
    assert pc.pending_bytes == 0 and not pc._pending


def test_entry_that_would_be_evicted_for_the_engines_last_pass_is_not_stored(engine, dense):
    from mlx_lm.models.cache import KVCache
    kv = KVCache()                                                       # another model's entry: 256 rows, 256 KB
    kv.update_and_fetch(mx.zeros((1, 4, 99, 64), mx.bfloat16), mx.zeros((1, 4, 99, 64), mx.bfloat16))
    mx.eval(kv.state)
    ids = prompt(103, 255) + [EOT] + [7, 8]                             # checkpoint at 256: its KV buffer is full
    live, grown = entry_bytes(engine, 257), entry_bytes(engine, 259)     # the 2 tail tokens add a 256-row step
    tail, other = grown - live, kv.nbytes
    budget = 2 * live + tail - 1                                         # the entry fits next to its copy, not the tail
    assert other + live + tail <= budget < other + 2 * live              # the other entry can stay if this one is not stored
    pc = fp.PromptCache(max_bytes=budget)
    x = prompt(102, 100)
    assert pc.save(pc.key(dense._model), x[:99], [kv], 0)
    run(engine, ids, pc)
    assert pc.fetch(pc.key(dense._model), x[:99])[1] == 99


def test_restored_snapshot_copies_only_the_kv_rows_it_needs(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    from mlx_fastpath.prompt_cache import cache_bytes
    monkeypatch.setitem(pf._state, "step", 64)
    pc = fp.PromptCache(snapshot_every=64)
    a = prompt(104, 330)
    run(engine, a, pc)                                                   # full entry at 320: 512 KV rows
    cache, covered = pc.fetch(pc.key(engine._model), a[:100])           # the snapshot at 64
    assert covered == 64
    assert cache_bytes(cache) == entry_bytes(engine, 65)                 # 256 rows, as a cache built to 64 tokens


def test_tail_growth_estimate_matches_a_sliding_window_cache_past_its_window():
    from mlx_lm.models.cache import RotatingKVCache
    from mlx_fastpath.prompt_cache import _tail_bytes, cache_bytes
    c = [RotatingKVCache(max_size=128)]
    for n in (100, 100):
        c[0].update_and_fetch(mx.zeros((1, 2, n, 64)), mx.zeros((1, 2, n, 64)))
    mx.eval(c[0].state)
    before, want = cache_bytes(c), _tail_bytes(c, 10)
    c[0].update_and_fetch(mx.zeros((1, 2, 10, 64)), mx.zeros((1, 2, 10, 64)))
    mx.eval(c[0].state)
    assert want == max(0, cache_bytes(c) - before)                       # a full window does not grow


def test_restoring_an_early_snapshot_makes_room_only_for_the_rows_it_copies(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    full, snap, small = entry_bytes(engine, 330), gdn_bytes(engine, 330), entry_bytes(engine, 65)
    stored = full + 4 * snap
    budget = 2 * full + 4 * snap + snap // 2                             # the prompt and its snapshots fit next to a copy
    assert stored + small <= budget < stored + full + snap               # a 64-token copy fits; the owner's size does not
    pc = fp.PromptCache(snapshot_every=64, max_bytes=budget)
    a = prompt(105, 330)
    run(engine, a, pc)
    assert len(pc) == 5
    cache, covered = pc.fetch(pc.key(engine._model), a[:100])           # the snapshot at 64
    assert covered == 64
    assert len(pc) == 5                                                  # nothing evicted for it


def test_nothing_stored_is_evicted_for_snapshots_of_a_prompt_whose_entry_cannot_fit(engine, dense, monkeypatch):
    import mlx_fastpath.prefill as pf
    from mlx_lm.models.cache import KVCache
    monkeypatch.setitem(pf._state, "step", 64)
    kv = KVCache()                                                       # another model's entry, 256 KB
    kv.update_and_fetch(mx.zeros((1, 4, 99, 64), mx.bfloat16), mx.zeros((1, 4, 99, 64), mx.bfloat16))
    mx.eval(kv.state)
    big, snap = entry_bytes(engine, 650), gdn_bytes(engine, 650)
    budget = kv.nbytes + big + snap // 2                                 # the working copy fits next to it; its entry not
    pc = fp.PromptCache(snapshot_every=64, max_bytes=budget)
    x = prompt(106, 100)
    assert pc.save(pc.key(dense._model), x[:99], [kv], 0)
    run(engine, prompt(107, 650), pc)
    assert pc.fetch(pc.key(dense._model), x[:99])[1] == 99


def test_junction_needs_512_tokens_past_a_reused_snapshot(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    doc, opening = prompt(108, 700), [7, 8]
    pc = fp.PromptCache(snapshot_every=256)
    run(engine, doc + prompt(109, 100) + [EOT] + opening, pc)            # snapshots at 256, 512
    run(engine, doc + prompt(110, 100) + [EOT] + opening, pc)            # reuses 512, leaves at 700: 188 tokens on
    assert pc.last["reused"] == 512
    third = doc + prompt(111, 100) + [EOT] + opening
    run(engine, third, pc)
    assert pc.last["reused"] == 512                                      # no junction snapshot at 700


def entries(pc):
    """(tokens, entry) of every stored entry, from the LRU order."""
    out = [(t, pc._lru._trie.get(k, t)) for lru in pc._lru._lru._lrus.values() for k, t in lru]
    assert len(out) == len(pc)
    return out


def test_byte_counters_equal_the_stored_entries_after_evictions_replacements_and_snapshot_drops(engine, dense, monkeypatch):
    import mlx_fastpath.prefill as pf
    from mlx_fastpath.prompt_cache import cache_bytes
    monkeypatch.setitem(pf._state, "step", 64)
    pc = fp.PromptCache(snapshot_every=64, max_entries=8, max_bytes=3 * entry_bytes(engine, 330))
    a = prompt(112, 330)
    steps = [(engine, a), (engine, prompt(113, 330)), (engine, a[:200] + prompt(114, 30)), (dense, prompt(115, 100)),
             (dense, prompt(115, 100) + prompt(116, 80)), (engine, prompt(117, 400)), (engine, a)]
    assert len(steps) > 3
    for eng, ids in steps:
        run(eng, ids, pc)
        stored = sum(cache_bytes(e.prompt_cache) for _, e in entries(pc))
        assert pc.nbytes == stored == pc._lru._n_bytes_by_type["user"]
    key = pc.key(engine._model)
    assert pc.save(key, entries(pc)[-1][0], tiny_state(engine), 0)       # replace the newest entry
    assert pc.nbytes == sum(cache_bytes(e.prompt_cache) for _, e in entries(pc)) == pc._lru._n_bytes_by_type["user"]


def test_storing_a_snapshot_never_evicts_the_entry_it_belongs_to(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    full, snap = entry_bytes(engine, 330), gdn_bytes(engine, 330)
    pc = fp.PromptCache(snapshot_every=64, max_bytes=2 * full + snap)    # exactly the entry, its copy and one snapshot
    a = prompt(118, 330)
    run(engine, a, pc)
    assert len(pc) == 2 and pc.nbytes == full + snap                     # the entry and its latest snapshot
    run(engine, a, pc)
    assert pc.last["reused"] == 320
    run(engine, a[:300] + prompt(119, 40), pc)
    assert pc.last["reused"] == 256                                      # the snapshot kept is the one at 256


def test_snapshots_make_way_for_their_entry_when_the_engines_last_pass_grows_the_kv(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    live, grown, snap = entry_bytes(engine, 257), entry_bytes(engine, 259), gdn_bytes(engine, 257)
    tail = grown - live                                                  # the 2 tail tokens add a 256-row step
    pc = fp.PromptCache(snapshot_every=64, max_bytes=2 * live + tail + snap)   # entry, grown copy, one snapshot
    ids = prompt(120, 255) + [EOT] + [7, 8]                             # entry at 256, snapshots at 64, 128, 192
    run(engine, ids, pc)
    assert len(pc) == 2 and pc.nbytes == live + snap
    run(engine, ids, pc)
    assert pc.last["reused"] == 256


def test_new_question_on_a_long_document_reuses_it_up_to_the_last_2048_boundary_by_default(engine):
    doc, opening = prompt(121, 3500), [7, 8]                          # 2048 by default, 3072 at 1024
    pc = fp.PromptCache()
    run(engine, doc + prompt(122, 20) + [EOT] + opening, pc)
    run(engine, doc + prompt(123, 20) + [EOT] + opening, pc)
    assert pc.last["reused"] == 2048


def test_no_more_snapshots_wait_than_can_be_stored(engine, monkeypatch):
    import mlx_fastpath.prefill as pf
    monkeypatch.setitem(pf._state, "step", 64)
    pc = fp.PromptCache(snapshot_every=64, max_entries=3)
    seen, inner = [], engine._inner
    def spy(x, cache=None, **kw):
        seen.append(len(pc._pending))
        return inner(x, cache=cache, **kw)
    monkeypatch.setattr(engine, "_inner", spy)
    run(engine, prompt(124, 650), pc)                                    # 9 snapshot points
    assert len(seen) > 3
    assert max(seen) == 2                                                # the entry and 2 snapshots fill max_entries
    assert len(pc) == 3


def test_storing_a_snapshot_with_no_room_beside_its_entry_leaves_the_entry(engine):
    pc = fp.PromptCache(max_bytes=10 << 20)
    key, ids = pc.key(engine._model), prompt(125, 300)
    from mlx_lm.models.cache import make_prompt_cache
    c = make_prompt_cache(engine._model)
    engine._inner(mx.array([ids]), cache=c)
    mx.eval([x.state for x in c])
    owner = pc._store(key, ids, c, 0)
    layers = [(i, x) for i, x in enumerate(c) if not x.is_trimmable()]
    nb = sum(x.nbytes for _, x in layers)
    pc._store_snapshot(key, ids[:100], layers, owner, ids, pc.max_bytes - owner.nbytes - nb + 1)
    assert len(pc) == 1 and pc.fetch(key, ids)[1] == 300


def test_mtp_run_with_rejected_drafts_leaves_the_stored_prompt_as_it_was():
    """Stand-in MTP head (allowed: the LLM) that drafts ids the model does not pick, so every verify rejects its drafts
    and rolls the working cache back. The prompt's stored state must still give the uncached tokens afterwards.
    With every draft rejected the engine takes its partial-accept path (commit_captured_prefix); its full-accept path
    and its slow fallback (rollback_after_verify) are not reached here."""
    eng = make_engine(5)
    ids = prompt(40, 200)
    want = plain(eng, ids)
    eng._has_mtp = True                                   # the engine's own MTP switch and draft step (private)

    def wrong_draft(hidden, token, mtp_cache):
        logits = mx.zeros((1, 1, TEXT["vocab_size"])).at[0, 0, (token * 7) % 290 + 1].add(1.0)
        return logits, hidden

    eng._mtp_draft = wrong_draft
    pc = fp.PromptCache()
    first = fp.generate(eng, ids, max_tokens=N_NEW, depth=2, cache=pc)            # stores the prompt, then decodes
    assert pc.last == {"reused": 0, "prefilled": 200}
    again = fp.generate(eng, ids, max_tokens=N_NEW, depth=2, cache=pc)            # decodes on a fetched copy
    assert pc.last == {"reused": 199, "prefilled": 1}
    for st in (first, again):
        assert st.drafts_attempted > 0 and st.drafts_accepted == 0
        assert st.text == want
    assert run(eng, ids, pc) == want
    assert pc.last == {"reused": 199, "prefilled": 1}

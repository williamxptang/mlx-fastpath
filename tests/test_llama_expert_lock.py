"""expert_lock.py: which experts are kept in RAM, which bytes of the model file that is, and that they get locked."""
import os
import resource
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import expert_lock  # noqa: E402

PAGE = expert_lock.PAGE


def tensor(layer, kind, offset, slice_bytes, n_expert=4):
    return {"layer": layer, "name": f"blk.{layer}.ffn_{kind}_exps.weight", "offset": offset,
            "nbytes": slice_bytes * n_expert, "n_expert": n_expert}


def test_one_expert_costs_its_slice_of_every_expert_tensor_of_its_layer():
    ts = [tensor(0, "gate", 0, 100), tensor(0, "up", 400, 100), tensor(0, "down", 800, 150), tensor(1, "gate", 1400, 70)]
    assert expert_lock.pair_bytes(ts) == {0: 350, 1: 70}


def test_decode_uses_count_only_lookups_of_at_most_8_tokens():
    lookups = [(0, 2, (1, 2)), (0, 2, (1, 3) * 8), (0, 2, (5, 6) * 9)]   # 1, 8 and 9 tokens of 2 experts each
    c = expert_lock.decode_counts(lookups)
    assert c[(0, 1)] == 9 and c[(0, 3)] == 8 and c[(0, 2)] == 1
    assert c[(0, 5)] == 0 and c[(0, 6)] == 0


def test_pick_keeps_the_most_used_pairs_that_fit_the_budget():
    counts = {(0, 1): 10, (1, 2): 9, (0, 3): 5, (0, 4): 0, (7, 0): 50}   # layer 7 is not in the file
    per = {0: 100, 1: 300}
    picked = expert_lock.pick(counts, per, 300)
    # (1, 2) is the second most used but does not fit after (0, 1); (0, 3) still does; (0, 4) would fit but was never
    # used, and layer 7 is not in the file
    assert picked == [(0, 1), (0, 3)]
    assert sum(per[il] for il, _ in picked) <= 300


def test_ranges_cover_every_picked_slice_in_whole_pages_and_nothing_twice():
    slice_bytes = PAGE + 1904                                   # not page aligned: slices share pages
    ts = [tensor(0, "gate", 1000, slice_bytes), tensor(0, "up", 1000 + 4 * slice_bytes, slice_bytes)]
    pairs = [(0, 1), (0, 2)]
    rs = expert_lock.ranges(ts, pairs)
    assert rs, "at least one range"
    assert all(s % PAGE == 0 and e % PAGE == 0 and s < e for s, e in rs)
    assert all(a[1] < b[0] for a, b in zip(rs, rs[1:])), "sorted, disjoint, touching ranges merged"
    for t in ts:
        for _, ex in pairs:
            s = t["offset"] + ex * slice_bytes
            assert any(rs_ <= s and s + slice_bytes <= re_ for rs_, re_ in rs)
    # experts 0 and 3 of each tensor are not wanted: less than the whole span is locked
    assert sum(e - s for s, e in rs) < ts[-1]["offset"] + ts[-1]["nbytes"] - ts[0]["offset"]


def test_an_expert_the_tensor_does_not_have_is_an_error():
    with pytest.raises(ValueError):
        expert_lock.ranges([tensor(0, "gate", 0, PAGE)], [(0, 4)])


def test_lock_ranges_locks_exactly_the_ranges_within_the_file(tmp_path):
    f = tmp_path / "m.bin"
    f.write_bytes(b"\1" * (5 * PAGE + 100))
    _, locked = expert_lock.lock_ranges(str(f), [(0, PAGE), (2 * PAGE, 6 * PAGE)])   # the last ends past the file
    assert locked == PAGE + (5 * PAGE + 100 - 2 * PAGE)


def test_lock_ranges_really_locks_so_a_too_small_memlock_limit_fails(tmp_path):
    f = tmp_path / "m.bin"
    f.write_bytes(b"\1" * (16 * PAGE))
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (PAGE, hard))
    try:
        with pytest.raises(OSError):
            expert_lock.lock_ranges(str(f), [(0, 16 * PAGE)])
    finally:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (soft, hard))


def test_a_lock_plan_made_for_another_model_file_is_refused():
    ts = [tensor(0, "gate", 0, 100), tensor(0, "up", 400, 100)]             # this file: 800 expert bytes
    plan = {"info": {"expert_bytes": 800}, "pairs": [[0, 1], [0, 3]]}
    assert expert_lock.plan_pairs(plan, ts) == [(0, 1), (0, 3)]
    other = {"info": {"expert_bytes": 1000}, "pairs": [[0, 1]]}               # planned on another quant of the model
    with pytest.raises(ValueError, match="another model file"):
        expert_lock.plan_pairs(other, ts)
    with pytest.raises(ValueError, match="another model file"):
        expert_lock.plan_pairs({"pairs": [[0, 1]]}, ts)                      # a plan that does not say

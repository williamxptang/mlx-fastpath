"""MoE cache trace analysis (research/llama_server/moe_trace.py): reading the MCT1 format and the per-layer view."""
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import moe_trace  # noqa: E402

MIB = 2**20


def trace_file(tmp_path, groups, lookups, n_used=2):
    """groups: [(layers, expert_bytes)], all on device 0 with equal host bytes per layer; lookups: [(layer, ids)]."""
    out = bytearray(b"MCT1") + struct.pack("<III", sum(len(l) for l, _ in groups), n_used, len(groups))
    dev_bytes = sum(len(l) * eb * 8 for l, eb in groups)
    for layers, eb in groups:
        out += struct.pack("<III", 0, 8, len(layers)) + struct.pack(f"<{len(layers)}I", *layers)
        out += struct.pack("<dd", 1.0, 1.0) + struct.pack("<QQQ", len(layers) * eb * 8, dev_bytes, 256)
        out += struct.pack("<I", 1) + struct.pack("<Q", eb)
    for il, ids in lookups:
        out += struct.pack("<iii", il, n_used, len(ids)) + struct.pack(f"<{len(ids)}i", *ids)
    p = tmp_path / "t.bin"
    p.write_bytes(bytes(out))
    return str(p)


def test_header_and_lookups_read_back(tmp_path):
    p = trace_file(tmp_path, [([0, 1], MIB)], [(0, [1, 2]), (1, [3, 4, 5, 6])])
    head, lookups = moe_trace.read_trace(p)
    assert head["n_used"] == 2 and head["groups"][0]["layers"] == [0, 1]
    assert head["groups"][0]["expert_bytes"] == MIB
    assert lookups == [(0, 2, (1, 2)), (1, 2, (3, 4, 5, 6))]


def test_oracle_gives_the_slots_to_the_most_used_experts(tmp_path):
    # one group, 2 layers, 4 slots (4 MiB cache / 1 MiB experts); layer 0 always uses experts 0 and 1; layer 1 uses
    # 6 and 7 once, then 2 and 3 seven times: the best fixed choice is 0, 1 of layer 0 and 2, 3 of layer 1
    look = [(0, [0, 1]) for _ in range(8)] + [(1, [6, 7])] + [(1, [2, 3]) for _ in range(7)]
    head, lookups = moe_trace.read_trace(trace_file(tmp_path, [([0, 1], MIB)], look))
    rows, s = moe_trace.analyse(head, lookups, cache_mib=4)
    by = {r["layer"]: r for r in rows}
    assert s["slots"] == [4]
    assert by[0]["oracle_slots"] == 2 and by[0]["oracle_hit"] == 1.0
    assert by[1]["oracle_slots"] == 2 and by[1]["oracle_hit"] == 7 / 8
    assert by[0]["distinct"] == 2 and by[1]["distinct"] == 4


def test_lru_counts_a_hit_only_for_an_expert_already_held(tmp_path):
    look = [(0, [0, 1]), (0, [0, 1]), (0, [2, 3]), (0, [0, 1])]    # 2 slots: the third lookup evicts 0 and 1
    head, lookups = moe_trace.read_trace(trace_file(tmp_path, [([0], MIB)], look))
    rows, s = moe_trace.analyse(head, lookups, cache_mib=2)
    assert rows[0]["lru_hit"] == 2 / 8


def test_lru_keeps_the_expert_used_most_recently(tmp_path):
    # 2 slots, one expert per token: using 0 again makes 1 the oldest, so 2 evicts 1 and the last 0 hits
    look = [(0, [0]), (0, [1]), (0, [0]), (0, [2]), (0, [0])]
    head, lookups = moe_trace.read_trace(trace_file(tmp_path, [([0], MIB)], look, n_used=1))
    rows, _ = moe_trace.analyse(head, lookups, cache_mib=2)
    assert rows[0]["lru_hit"] == 2 / 5


def bound_and_lru(tmp_path, look, n_used=1, cache_mib=2):
    head, lookups = moe_trace.read_trace(trace_file(tmp_path, [([0], MIB)], look, n_used=n_used))
    rows, s = moe_trace.analyse(head, lookups, cache_mib=cache_mib)
    assert s["bound_hit"] == rows[0]["bound_hit"]
    return rows[0]["bound_hit"], rows[0]["lru_hit"]


def test_bound_evicts_the_expert_needed_furthest_ahead(tmp_path):
    # 2 slots: when 2 arrives, 0 is needed at step 3 and 1 at step 5, so the bound drops 1: 0 and 2 hit (LRU drops 0)
    assert bound_and_lru(tmp_path, [(0, [0]), (0, [1]), (0, [2]), (0, [0]), (0, [2]), (0, [1])]) == (2 / 6, 1 / 6)


def test_bound_does_not_cache_an_expert_needed_after_every_held_one(tmp_path):
    # 2 slots: 2 is needed again only at the end, after 0 and 1 twice, so caching it would cost a hit
    look = [(0, [0]), (0, [1]), (0, [2]), (0, [0]), (0, [1]), (0, [0]), (0, [1]), (0, [2])]
    assert bound_and_lru(tmp_path, look)[0] == 4 / 8


def test_bound_frees_the_slot_of_an_expert_not_needed_again(tmp_path):
    # 2 slots: after 0's last use its slot takes 2, which hits at the end
    assert bound_and_lru(tmp_path, [(0, [0]), (0, [1]), (0, [0]), (0, [2]), (0, [1]), (0, [2])])[0] == 3 / 6


def test_bound_counts_a_bypassed_lookup_as_misses(tmp_path):
    # middle lookup: 8 experts > 2 slots, so 0 and 1 miss there although they are held
    look = [(0, [0, 1]), (0, [0, 1, 4, 5, 6, 7, 8, 9]), (0, [0, 1])]
    assert bound_and_lru(tmp_path, look, n_used=2)[0] == 2 / 12


def test_a_lookup_larger_than_the_cache_bypasses_it(tmp_path):
    look = [(0, [0, 1]), (0, [4, 5, 6, 7, 2, 3, 8, 9]), (0, [0, 1])]   # middle one: 8 experts > 2 slots, 4 tokens
    head, lookups = moe_trace.read_trace(trace_file(tmp_path, [([0], MIB)], look))
    rows, _ = moe_trace.analyse(head, lookups, cache_mib=2)
    assert rows[0]["lru_hit"] == 2 / 12                            # the last lookup still finds 0 and 1


def test_loop_alias_lets_a_repeated_layer_hit_its_physical_experts(tmp_path):
    # layers 2 and 3 are the second and third pass of layer 1 (same weights); 1 slot: keyed apart, the passes evict
    # each other
    look = [(1, [5]), (2, [5]), (3, [5]), (1, [5])]
    head, lookups = moe_trace.read_trace(trace_file(tmp_path, [([0, 1, 2, 3], MIB)], look, n_used=1))
    _, apart = moe_trace.analyse(head, lookups, cache_mib=1)
    _, shared = moe_trace.analyse(*moe_trace.alias_loop(head, lookups, start=1, end=2, n_phys=2), cache_mib=1)
    assert (apart["lru_hit"], shared["lru_hit"]) == (0, 3 / 4)


def test_loop_alias_counts_each_physical_layer_once_in_the_split(tmp_path):
    # group 0: layer 0; group 1: layer 1 and its second pass 2. Counted per pass, group 1 gets 2/3 of 6 MiB;
    # counted once, each group holds one physical layer and gets half
    head, lookups = moe_trace.read_trace(trace_file(tmp_path, [([0], MIB), ([1, 2], MIB)], [(0, [0, 1])]))
    assert moe_trace.analyse(head, lookups, cache_mib=6)[1]["slots"] == [2, 4]
    assert moe_trace.analyse(*moe_trace.alias_loop(head, lookups, start=1, end=2, n_phys=2), cache_mib=6)[1]["slots"] == [3, 3]

"""Per-layer view of a llama.cpp MoE cache trace (LLAMA_MOE_CACHE_TRACE, format "MCT1", fork's llama-moe-cache.cpp).

For each layer, over the decode lookups (at most 8 tokens per lookup, the speed-critical path):
  uses / distinct experts used / experts covering 50 % and 80 % of the uses (how skewed the layer is);
  oracle: the cache's slots of the layer's group given to the most used (layer, expert) pairs of the whole run
          (the best any fixed choice could do): slots per layer and the decode hit rate each layer would get;
  bound:  Belady's MIN (perfect foresight, optional admission): the most hits any cache of these slots could get.
  LRU:    a plain LRU over the group's lookups in order (lookups larger than the group's slots bypass it, as in the
          cache): slots per layer, averaged over the decode lookups, and each layer's decode hit rate.
The real cache is a frequency-class LRU; compare the LRU's overall hit rate with the server's log to see how close.

usage: python3 -I moe_trace.py runs/moe-trace.bin --cache-mib 2700 [--json out.json] [--loop 6,18,24]
Nothing but the Python standard library."""
import argparse
import collections
import heapq
import json
import struct
import sys


def read_trace(path):
    data = open(path, "rb").read()
    if data[:4] != b"MCT1":
        raise ValueError("not an MCT1 trace")
    off = 4

    def take(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, data, off)
        off += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    n_layer, n_used, n_group = take("III")
    groups = []
    for _ in range(n_group):
        dev, n_expert, nl = take("III")
        layers = list(take(f"{nl}I")) if nl > 1 else [take("I")]
        split, split_sum = take("dd")
        g_bytes, d_bytes, align = take("QQQ")
        nt = take("I")
        per = take(f"{nt}Q") if nt > 1 else (take("Q"),)
        groups.append({"device": dev, "n_expert": n_expert, "layers": layers, "split": split, "split_sum": split_sum,
                       "host_bytes": g_bytes, "device_host_bytes": d_bytes, "expert_bytes": sum(per)})
    lookups = []
    while off + 12 <= len(data):
        il, used, n_ids = struct.unpack_from("<iii", data, off); off += 12
        if off + 4 * n_ids > len(data):
            break                                     # a record cut by the end of the run
        ids = struct.unpack_from(f"<{n_ids}i", data, off); off += 4 * n_ids
        lookups.append((il, used, ids))
    return {"n_layer": n_layer, "n_used": n_used, "groups": groups}, lookups


def alias_loop(head, lookups, start, end, n_phys):
    """A looped model (inkling2_loop: layers n_phys.. are further passes of layers [start, end)) keyed by physical layer,
    as a cache would see it if every pass of a layer shared its slots: each group keeps its physical layers, counted
    once in the split of the cache. -> (head, lookups) for analyse()."""
    phys = lambda il: il if il < n_phys else start + (il - n_phys) % (end - start)
    groups, dev_bytes = [], collections.Counter()
    for g in head["groups"]:
        layers = sorted({phys(il) for il in g["layers"]})
        host = g["host_bytes"] * len(layers) // len(g["layers"])
        groups.append(dict(g, layers=layers, host_bytes=host)); dev_bytes[g["device"]] += host
    for g in groups:
        g["device_host_bytes"] = dev_bytes[g["device"]]
    return dict(head, n_layer=n_phys, groups=groups), [(phys(il), used, ids) for il, used, ids in lookups]


def slots_of(group, cache_mib):
    budget = cache_mib * 2**20 * group["split"] / group["split_sum"] * group["host_bytes"] / group["device_host_bytes"]
    return int(budget // group["expert_bytes"])


def coverage(counter, share):
    total, run = sum(counter.values()), 0
    for i, (_, c) in enumerate(counter.most_common(), 1):
        run += c
        if run >= share * total:
            return i
    return 0


def bound_hits(head, lookups, slots):
    """Belady's MIN per group with optional admission: the most decode hits any cache of that many slots could get on
    this run (it knows every future lookup; a miss is served by the CPU, so an expert needed later than every held one
    is not cached). Lookups larger than the slots bypass, as in the cache. -> Counter layer -> decode hits."""
    group_of = {il: gi for gi, g in enumerate(head["groups"]) for il in g["layers"]}
    seq = [[] for _ in head["groups"]]                              # per group: (key, decode weight)
    for il, used, ids in lookups:
        gi = group_of[il]; uniq = list(dict.fromkeys(ids))
        if len(uniq) > slots[gi]:
            continue
        decode = len(ids) // used <= 8
        seq[gi].extend(((il, e), ids.count(e) if decode else 0) for e in uniq)
    hits = collections.Counter()
    for gi, accesses in enumerate(seq):
        nxt, last = [0] * len(accesses), {}
        for i in range(len(accesses) - 1, -1, -1):
            k = accesses[i][0]; nxt[i] = last.get(k, float("inf")); last[k] = i
        held, heap = {}, []                                         # key -> next use; max-heap of (-next use, key)
        for i, (k, w) in enumerate(accesses):
            if k in held:
                hits[k[0]] += w
            elif nxt[i] == float("inf"):
                continue
            elif len(held) >= slots[gi]:
                while True:
                    nu, kk = heap[0]
                    if held.get(kk) == -nu:
                        break
                    heapq.heappop(heap)                             # stale entry
                if -nu < nxt[i]:
                    continue                                        # every held expert is needed sooner: do not cache
                heapq.heappop(heap); del held[kk]
            if nxt[i] == float("inf"):
                del held[k]                                         # a hit never needed again frees its slot
                continue
            held[k] = nxt[i]; heapq.heappush(heap, (-nxt[i], k))
    return hits


def analyse(head, lookups, cache_mib):
    group_of = {il: gi for gi, g in enumerate(head["groups"]) for il in g["layers"]}
    slots = [slots_of(g, cache_mib) for g in head["groups"]]
    decode_use = collections.defaultdict(collections.Counter)       # layer -> expert -> decode uses
    for il, used, ids in lookups:
        if len(ids) // used <= 8:
            decode_use[il].update(ids)
    # oracle: per group, the most used (layer, expert) pairs of the run
    oracle_slots, oracle_hits = collections.Counter(), collections.Counter()
    for gi, g in enumerate(head["groups"]):
        pairs = collections.Counter({(il, e): c for il in g["layers"] for e, c in decode_use[il].items()})
        for (il, e), c in pairs.most_common(slots[gi]):
            oracle_slots[il] += 1; oracle_hits[il] += c
    # plain LRU per group
    lru = [collections.OrderedDict() for _ in head["groups"]]
    held = collections.Counter()                                    # layer -> slots held now
    held_sum, n_decode = collections.Counter(), 0
    hits, looks = collections.Counter(), collections.Counter()
    for il, used, ids in lookups:
        gi = group_of[il]; cache = lru[gi]
        uniq = list(dict.fromkeys(ids))
        decode = len(ids) // used <= 8
        if decode:
            looks[il] += len(ids)
        if len(uniq) > slots[gi]:
            continue                                                # bigger than the cache: bypasses it, all misses
        for e in uniq:
            k = (il, e)
            if k in cache:
                cache.move_to_end(k)
                if decode: hits[il] += ids.count(e)
            else:
                if len(cache) >= slots[gi]:
                    (ol, _), _ = cache.popitem(last=False); held[ol] -= 1
                cache[k] = True; held[il] += 1
        if decode:
            if il == head["groups"][gi]["layers"][0] and gi == 0:
                n_decode += 1
                for l, h in held.items():
                    held_sum[l] += h
    bound = bound_hits(head, lookups, slots)
    rows = []
    for il in sorted(decode_use):
        u = decode_use[il]; total = sum(u.values())
        rows.append({"layer": il, "group": group_of[il], "uses": total, "distinct": len(u),
                     "cover50": coverage(u, 0.5), "cover80": coverage(u, 0.8),
                     "oracle_slots": oracle_slots[il], "oracle_hit": oracle_hits[il] / total if total else 0,
                     "lru_slots": held_sum[il] / n_decode if n_decode else 0,
                     "lru_hit": hits[il] / looks[il] if looks[il] else 0,
                     "bound_hit": bound[il] / looks[il] if looks[il] else 0})
    tot = sum(r["uses"] for r in rows)
    summary = {"slots": slots, "groups": [{"layers": g["layers"], "expert_mib": g["expert_bytes"] / 2**20}
                                          for g in head["groups"]],
               "decode_uses": tot,
               "oracle_hit": sum(oracle_hits.values()) / tot if tot else 0,
               "lru_hit": sum(hits.values()) / sum(looks.values()) if looks else 0,
               "bound_hit": sum(bound.values()) / sum(looks.values()) if looks else 0}
    return rows, summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("trace"); ap.add_argument("--cache-mib", type=float, required=True); ap.add_argument("--json")
    ap.add_argument("--loop", help="START,END,NPHYS: key the passes of a looped model by physical layer (alias_loop)")
    a = ap.parse_args(argv)
    head, lookups = read_trace(a.trace)
    if a.loop:
        start, end, n_phys = map(int, a.loop.split(","))
        head, lookups = alias_loop(head, lookups, start, end, n_phys)
    rows, s = analyse(head, lookups, a.cache_mib)
    print(f"lookups {len(lookups)}, groups {len(head['groups'])}, slots per group {s['slots']}, "
          f"expert MiB per group {[round(g['expert_mib'], 2) for g in s['groups']]}")
    print(f"decode uses {s['decode_uses']}, hit rate: oracle {s['oracle_hit']:.1%}, LRU {s['lru_hit']:.1%}, "
          f"bound {s['bound_hit']:.1%}")
    print("layer grp  distinct cover50 cover80 | oracle slots hit | LRU slots hit | bound hit")
    for r in rows:
        print(f"{r['layer']:5d} {r['group']:3d} {r['distinct']:9d} {r['cover50']:7d} {r['cover80']:7d} | "
              f"{r['oracle_slots']:12d} {r['oracle_hit']:4.0%} | {r['lru_slots']:9.1f} {r['lru_hit']:4.0%} | "
              f"{r['bound_hit']:9.0%}")
    if a.json:
        json.dump({"summary": s, "layers": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

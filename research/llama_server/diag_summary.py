"""Summarise diag-sample.sh files (one line a second of kernel counters during a phase of the pressure test): rates per
second over the whole phase, the drive's request size, queue depth and busy share, stall shares, the server threads'
states and the kernel stacks its waiting threads were in most often.

usage: python3 diag_summary.py FILE.diag [...]
"""
import collections
import sys

PAGE = 4096
COUNTERS = ("vm.pgscan_kswapd", "vm.pgscan_direct", "vm.pgsteal_kswapd", "vm.pgsteal_direct", "vm.allocstall_normal",
            "vm.allocstall_movable", "vm.pgmajfault", "vm.workingset_refault_file", "vm.pswpin", "vm.pswpout",
            "cg.pgscan", "cg.pgsteal", "cg.pgmajfault", "cg.workingset_refault_file", "cg.max_events")


def parse(lines):
    """-> [(values: {key: float}, stacks: [str])] for each sample line"""
    rows = []
    for line in lines:
        values, stacks = {}, []
        for item in line.split():
            key, _, value = item.partition("=")
            if key == "stack":
                stacks.append(value)
            elif value:
                values[key] = float(value)
        if "t" in values:
            rows.append((values, stacks))
    return rows


def summary(rows):
    """rates over the phase, from its first and last sample; needs two samples"""
    if len(rows) < 2:
        raise ValueError(f"a phase needs at least two samples, got {len(rows)}")
    a, b = rows[0][0], rows[-1][0]
    dt = b["t"] - a["t"]
    d = lambda k: b[k] - a[k]
    out = {"seconds": dt, "samples": len(rows)}
    for k in COUNTERS:
        if k in a and k in b:
            out[k + "/s"] = d(k) / dt
    for k in ("vm.pgscan_kswapd", "vm.pgscan_direct", "vm.pgsteal_kswapd", "vm.pgsteal_direct", "cg.pgscan",
              "cg.pgsteal", "vm.workingset_refault_file", "cg.workingset_refault_file"):
        if k + "/s" in out:
            out[k + " MiB/s"] = out[k + "/s"] * PAGE / 2**20
    reads = d("disk.reads")
    out["disk read MiB/s"] = d("disk.sectors") * 512 / 2**20 / dt
    out["disk KiB per read"] = d("disk.sectors") * 512 / 1024 / reads if reads else 0.0
    out["disk busy share"] = d("disk.busy_ms") / 1000 / dt
    out["disk requests in flight"] = d("disk.queue_ms") / 1000 / dt
    for k in ("psi.memory.some", "psi.memory.full", "psi.io.some", "psi.io.full"):
        out[k + " share"] = d(k) / 1e6 / dt          # PSI totals are microseconds stalled
    for s in ("R", "D", "S"):
        out["threads " + s] = sum(v["thr." + s] for v, _ in rows) / len(rows)
    out["cg.current GiB"] = b["cg.current"] / 2**30
    return out


def top_stacks(rows, n=8):
    """the kernel stacks the waiting (D) threads were seen in, most often first: [(stack, share of D sightings)]"""
    seen = collections.Counter(s for _, stacks in rows for s in stacks)
    total = sum(seen.values())
    return [(s, c / total) for s, c in seen.most_common(n)] if total else []


def main(paths):
    for path in paths:
        rows = parse(open(path))
        print(f"== {path}")
        for k, v in summary(rows).items():
            print(f"  {k:36s} {v:14.3f}")
        for s, share in top_stacks(rows):
            print(f"  D {share:6.1%}  {s}")


if __name__ == "__main__":
    main(sys.argv[1:])

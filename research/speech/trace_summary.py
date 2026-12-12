"""Summarise a BREEZE_GRAPH_TRACE log (patches/0004-measure-ggml-cuda-graph-trace.patch) per graph size.

ggml prints one TRACE line per CUDA-graph check: the graph's key (its first node's address), node count, whether
warm-up had completed before this call, whether the graph changed since the last call with that key, and the first
changed node (-1 when none was compared: a new key or a new node count). ggml launches the call as a CUDA graph
exactly when it did not change (warm-up completes on such a call and launches it too), so `launched` counts
`changed=0` calls.

Usage: python -I research/speech/trace_summary.py runs/trace-*.log
"""
import collections
import re
import sys

TRACE = re.compile(r"TRACE key=(\S+) nodes=(\d+) warm=([01]) changed=([01]) diff=(-?\d+) op=(\S+)")
FRAMES = re.compile(r"over (\d+) frames")


def summarize(text):
    """{nodes: {calls, launched, changed, keys, first_diff}} and the frame count of one trace log."""
    sizes = {}
    for m in TRACE.finditer(text):
        key, nodes, _warm, changed, diff, op = m.groups()
        s = sizes.setdefault(int(nodes), dict(calls=0, launched=0, changed=0, keys=set(),
                                              first_diff=collections.Counter()))
        s["calls"] += 1
        s["keys"].add(key)
        if changed == "1":
            s["changed"] += 1
            s["first_diff"]["none compared" if diff == "-1" else f"node {diff} {op}"] += 1
        else:
            s["launched"] += 1
    frames = FRAMES.search(text)
    if not sizes or not frames:
        raise ValueError("no TRACE lines or no counts line: not a BREEZE_GRAPH_TRACE log")
    return sizes, int(frames.group(1))


def line(name, sizes, frames):
    parts = []
    for nodes, s in sorted(sizes.items(), key=lambda kv: -kv[1]["calls"]):
        diffs = ", ".join(f"{k} {v}" for k, v in s["first_diff"].most_common())
        parts.append(f"{nodes} nodes: {s['calls']} calls, {s['launched']} as CUDA graph, {s['changed']} changed"
                     f"{' (' + diffs + ')' if diffs else ''}, {len(s['keys'])} keys")
    return f"{name} frames {frames} | " + "; ".join(parts)


def main(paths):
    for p in paths:
        with open(p) as f:
            sizes, frames = summarize(f.read())
        print(line(p.rsplit("/", 1)[-1], sizes, frames))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

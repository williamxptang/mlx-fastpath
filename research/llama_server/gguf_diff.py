"""Compare two GGUF files tensor by tensor: same names, shapes and quant types, and which tensors' bytes differ.

usage: python3 -I gguf_diff.py old.gguf new.gguf [--gguf-py <pc>/EVO/llama.cpp/source/gguf-py]
Prints the tensors whose type, shape or bytes differ and a one-line verdict. Needs numpy (gguf-py)."""
import argparse
import hashlib
import sys


def tensors(path):
    import gguf
    r = gguf.GGUFReader(path)
    return {t.name: (t.tensor_type.name, tuple(int(x) for x in t.shape), hashlib.sha256(t.data.tobytes()).hexdigest())
            for t in r.tensors}


def diff(old, new):
    """-> (only in old, only in new, type or shape changed, bytes changed), each a sorted list of names"""
    common = old.keys() & new.keys()
    layout = sorted(n for n in common if old[n][:2] != new[n][:2])
    data = sorted(n for n in common if old[n][:2] == new[n][:2] and old[n][2] != new[n][2])
    return sorted(old.keys() - new.keys()), sorted(new.keys() - old.keys()), layout, data


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("old"); ap.add_argument("new"); ap.add_argument("--gguf-py", default="<pc>/EVO/llama.cpp/source/gguf-py")
    a = ap.parse_args(argv)
    sys.path.insert(0, a.gguf_py)
    old, new = tensors(a.old), tensors(a.new)
    gone, added, layout, data = diff(old, new)
    for label, names in (("only in old", gone), ("only in new", added), ("type/shape changed", layout)):
        for n in names:
            print(f"{label}: {n} {old.get(n, new.get(n))[:2]}")
    for n in data:
        print(f"bytes changed: {n} {old[n][0]} {old[n][1]}")
    same_layout = not (gone or added or layout)
    print(f"{len(old)} tensors; same names, shapes and quant types: {same_layout}; bytes changed in {len(data)}: "
          f"{sorted({n.split('.')[1] if n.startswith('blk.') else n for n in data})}")


if __name__ == "__main__":
    main()

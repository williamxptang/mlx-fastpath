"""Plan 4 part D5, the accuracy gate for the depth-decoder changes (report.md E7: KLD with a control, pinned corpus).

A base run of Breeze-TTS-2.cpp-fp's breeze-cli dumps every depth-decoder frame it runs (BREEZE_DEPTH_DUMP: the frame's
inputs and the codes it drew). breeze-depth-logits replays those frames teacher forced under one config (the dumped codes
condition every codebook step) and writes each step's sampling logits (after CFG and temperature; the top-k cut is left
out). So every config has a token distribution at the same (frame, step) positions under the same conditioning, and two
configs can be compared position by position: KL(P_ref || P_cand) of the softmax, and whether the most likely token is
the same.

The gate, fixed before the run (results.md "D5: the KLD gate"):
  control   C = f16 -> q8_0 base: the weight quantization the read-aloud app already ships
  noise     N = q8_0 base -> q8_0 base, run again
  a candidate X (q8_0 with the change) PASSES when, measured q8_0 base -> X:
    mean KLD <= 0.1 x C's mean, 99th-percentile KLD <= C's 99th percentile, same top token >= C's same top token;
  and it is UNRESOLVED (the gate cannot tell) when N's mean KLD > 0.1 x C's mean.

Usage: python3 -I depth_kld.py --pair control f16.bin q8.bin --pair noise q8.bin q8-2.bin --pair qkv q8.bin q8-qkv.bin
           --pair attn q8.bin q8-attn.bin --control control --noise noise --candidates qkv attn
Prints one JSON object (each pair's numbers and each candidate's verdict); exit 0 when every candidate PASSES, else 1.
"""
import argparse
import json
import sys

import numpy as np

MEAN_SHARE = 0.1   # a candidate may add at most this share of the shipped quantization's mean KLD


def read_logits(path):
    """Yield each frame's logits, an (n_dist, vocab) float32 array, from a breeze-depth-logits file."""
    with open(path, "rb") as f:
        while True:
            head = f.read(8)
            if not head:
                return
            if len(head) != 8:
                raise ValueError(f"{path}: frame header cut short")
            n, vocab = np.frombuffer(head, dtype="<i4")
            if n < 1 or vocab < 2:
                raise ValueError(f"{path}: bad frame header {n} x {vocab}")
            body = f.read(int(n) * int(vocab) * 4)
            if len(body) != int(n) * int(vocab) * 4:
                raise ValueError(f"{path}: frame cut short")
            yield np.frombuffer(body, dtype="<f4").reshape(int(n), int(vocab))


def log_softmax(x):
    x = x.astype(np.float64)
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def position_stats(ref, cand):
    """Per distribution (row): KL(P_ref || P_cand) and whether both put the most mass on the same token."""
    lp, lq = log_softmax(ref), log_softmax(cand)
    kld = np.maximum((np.exp(lp) * (lp - lq)).sum(axis=1), 0.0)
    same = ref.argmax(axis=1) == cand.argmax(axis=1)
    return kld, same


def compare(ref_path, cand_path):
    """Summary of KL(ref || cand) over every position of two logits files of the same frames."""
    klds, sames, frames = [], [], 0
    ref_frames, cand_frames = read_logits(ref_path), read_logits(cand_path)
    for ref in ref_frames:
        cand = next(cand_frames, None)
        if cand is None:
            raise ValueError(f"{cand_path} has fewer frames than {ref_path}")
        if ref.shape != cand.shape:
            raise ValueError(f"frame {frames}: shapes differ, {ref.shape} vs {cand.shape}")
        kld, same = position_stats(ref, cand)
        klds.append(kld)
        sames.append(same)
        frames += 1
    if next(cand_frames, None) is not None:
        raise ValueError(f"{cand_path} has more frames than {ref_path}")
    if frames == 0:
        raise ValueError(f"{ref_path} holds no frames")
    kld, same = np.concatenate(klds), np.concatenate(sames)
    return {"frames": frames, "positions": int(kld.size), "mean": float(kld.mean()),
            "median": float(np.median(kld)), "p99": float(np.percentile(kld, 99)),
            "p999": float(np.percentile(kld, 99.9)), "max": float(kld.max()),
            "same_top": float(same.mean())}


def verdicts(stats, control, noise, candidates):
    """Each candidate's verdict against the control and the noise floor, by the rule above."""
    c, n = stats[control], stats[noise]
    limit = MEAN_SHARE * c["mean"]
    out = {}
    for tag in candidates:
        x = stats[tag]
        checks = {"mean": x["mean"] <= limit, "p99": x["p99"] <= c["p99"], "same_top": x["same_top"] >= c["same_top"]}
        if n["mean"] > limit:
            verdict = "UNRESOLVED"
        else:
            verdict = "PASS" if all(checks.values()) else "FAIL"
        out[tag] = {"verdict": verdict, "mean_limit": limit, "p99_limit": c["p99"],
                    "same_top_floor": c["same_top"], "checks": checks}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", nargs=3, action="append", required=True, metavar=("TAG", "REF", "CAND"))
    ap.add_argument("--control", required=True)
    ap.add_argument("--noise", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    a = ap.parse_args(argv)
    tags = [p[0] for p in a.pair]
    missing = [t for t in [a.control, a.noise, *a.candidates] if t not in tags]
    if missing or len(set(tags)) != len(tags):
        ap.error(f"every role needs exactly one --pair; missing {missing}, tags {tags}")
    stats = {tag: compare(ref, cand) for tag, ref, cand in a.pair}
    result = {"pairs": stats, "verdicts": verdicts(stats, a.control, a.noise, a.candidates)}
    print(json.dumps(result, indent=1))
    return 0 if all(v["verdict"] == "PASS" for v in result["verdicts"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())

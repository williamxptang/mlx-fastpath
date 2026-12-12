"""Where a candidate's KLD from base sits (reported, not part of the gate): the share of positions where the logits
differ at all, and the mean KLD per codebook step. Usage: python3 -I kld_breakdown.py <ref.bin> <cand.bin>"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I leaves the script's folder off the path
from depth_kld import position_stats, read_logits  # noqa: E402


def breakdown(ref_path, cand_path):
    by_step, differ, total = None, 0, 0
    cand_frames = read_logits(cand_path)
    for ref in read_logits(ref_path):
        cand = next(cand_frames, None)
        if cand is None or cand.shape != ref.shape or (by_step is not None and ref.shape[0] != len(by_step)):
            raise ValueError("the files do not hold the same frames")
        kld, _ = position_stats(ref, cand)
        by_step = kld if by_step is None else by_step + kld
        differ += int((ref != cand).any(axis=1).sum())
        total += ref.shape[0]
    if by_step is None or next(cand_frames, None) is not None:
        raise ValueError("the files do not hold the same frames")
    frames = total // len(by_step)
    return {"positions": total, "differ": differ, "share_differ": differ / total,
            "mean_kld_by_step": [float(x / frames) for x in by_step]}


if __name__ == "__main__":
    print(json.dumps(breakdown(sys.argv[1], sys.argv[2])))

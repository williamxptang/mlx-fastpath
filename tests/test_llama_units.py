"""Every systemd unit the PC-02 scripts start (servers, lock helper, code checks, memory hog) has a memory cap and no
swap: the owner's rule for runs on PC-02 (never swap, stay inside a cap)."""
import glob
import os
import re

D = os.path.join(os.path.dirname(__file__), "..", "research", "llama_server")
SCRIPTS = sorted(glob.glob(os.path.join(D, "*.sh")) + [os.path.join(D, "qwen4-mode")])


def unit_starts():
    """-> [(script, each systemd-run command with its continuation lines joined)]; comment lines and the words
    "systemd-run" inside a comment are not commands"""
    out = []
    for path in SCRIPTS:
        lines = [l for l in open(path).read().replace("\\\n", " ").splitlines() if not l.lstrip().startswith("#")]
        out += [(os.path.basename(path), l) for l in lines if re.search(r"\bsystemd-run\s+-", l)]
    return out


def test_every_unit_has_a_memory_cap_and_no_swap():
    starts = unit_starts()
    assert len(starts) >= 10, "the scripts start their servers and checks through systemd-run"
    no_cap = [(f, l.strip()[:90]) for f, l in starts if not re.search(r"-p MemoryMax=\S+", l)]
    swaps = [(f, l.strip()[:90]) for f, l in starts if "-p MemorySwapMax=0" not in l]
    assert no_cap == [] and swaps == []


def test_no_unit_cap_is_above_the_server_cap():
    # 26 GiB of PC-02's 32 GB: a cap written as a number (a computed one, like the memory hog's, is sized at run time)
    unit = {"": 1, "K": 2**10, "M": 2**20, "G": 2**30}
    caps = [(f, int(m.group(1)) * unit[m.group(2)]) for f, l in unit_starts()
            for m in [re.search(r"-p MemoryMax=(\d+)([KMG]?)(?=\s)", l)] if m]
    assert len(caps) >= 10
    assert [(f, c) for f, c in caps if c > 26 * 2**30] == []

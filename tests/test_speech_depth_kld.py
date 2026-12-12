"""depth_kld.py compares two configs' teacher-forced depth-decoder logits position by position (KL of the reference's
distribution to the candidate's, and the same most likely token) and applies the D5 gate: a candidate passes only
within a share of the shipped quantization's KLD on mean, 99th percentile and top-token agreement, and the gate refuses
to decide when two runs of the same config already differ by that much."""
import math

import numpy as np
import pytest

from research.speech import depth_kld as dk


def write_logits(path, frames):
    with open(path, "wb") as f:
        for fr in frames:
            fr = np.asarray(fr, dtype="<f4")
            f.write(np.array(fr.shape, dtype="<i4").tobytes())
            f.write(fr.tobytes())
    return str(path)


def test_kl_is_taken_from_the_reference_to_the_candidate(tmp_path):
    # P = (1/2, 1/2), Q = (1/4, 3/4): KL(P||Q) = ln(4/3) / 2, KL(Q||P) is another number
    ref = write_logits(tmp_path / "ref.bin", [[[0.0, 0.0]]])
    cand = write_logits(tmp_path / "cand.bin", [[[0.0, math.log(3.0)]]])
    s = dk.compare(ref, cand)
    assert s["mean"] == pytest.approx(math.log(4 / 3) / 2, rel=1e-6)  # the logits are stored as float32
    assert s["positions"] == 1 and s["frames"] == 1


def test_identical_logits_differ_by_nothing_and_a_moved_top_token_is_counted(tmp_path):
    same = [[[1.0, 2.0, 0.5], [3.0, 0.0, 0.0]], [[0.0, 0.1, 0.2], [5.0, 4.0, 1.0]]]
    moved = [[[1.0, 2.0, 0.5], [3.0, 0.0, 0.0]], [[0.0, 0.1, 0.2], [4.0, 5.0, 1.0]]]
    a = write_logits(tmp_path / "a.bin", same)
    s = dk.compare(a, write_logits(tmp_path / "b.bin", same))
    assert (s["mean"], s["max"], s["same_top"], s["positions"]) == (0.0, 0.0, 1.0, 4)
    m = dk.compare(a, write_logits(tmp_path / "c.bin", moved))
    assert m["same_top"] == 0.75 and m["max"] > 0


@pytest.mark.parametrize("ref, cand", [
    ([[[0.0, 1.0]]], [[[0.0, 1.0]], [[0.0, 1.0]]]),        # the candidate has an extra frame
    ([[[0.0, 1.0]], [[0.0, 1.0]]], [[[0.0, 1.0]]]),        # the candidate lacks a frame
    ([[[0.0, 1.0]]], [[[0.0, 1.0, 2.0]]]),                 # another vocabulary
])
def test_files_of_different_frames_are_refused(tmp_path, ref, cand):
    with pytest.raises(ValueError):
        dk.compare(write_logits(tmp_path / "r.bin", ref), write_logits(tmp_path / "c.bin", cand))


def test_a_cut_short_or_empty_file_is_refused(tmp_path):
    full = write_logits(tmp_path / "full.bin", [[[0.0, 1.0, 2.0]]])
    cut = tmp_path / "cut.bin"
    cut.write_bytes(open(full, "rb").read()[:-4])
    with pytest.raises(ValueError):
        dk.compare(full, str(cut))
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    with pytest.raises(ValueError):
        dk.compare(str(empty), str(empty))


CONTROL = {"mean": 0.010, "p99": 0.100, "same_top": 0.95}


@pytest.mark.parametrize("cand, noise_mean, verdict", [
    ({"mean": 0.0009, "p99": 0.05, "same_top": 0.99}, 0.0, "PASS"),
    ({"mean": 0.0011, "p99": 0.05, "same_top": 0.99}, 0.0, "FAIL"),    # mean above a tenth of the control's
    ({"mean": 0.0005, "p99": 0.11, "same_top": 0.99}, 0.0, "FAIL"),    # 99th percentile above the control's
    ({"mean": 0.0005, "p99": 0.05, "same_top": 0.94}, 0.0, "FAIL"),    # loses the top token more than the control
    ({"mean": 0.0005, "p99": 0.05, "same_top": 0.99}, 0.0011, "UNRESOLVED"),  # run-to-run noise above the limit
    ({"mean": 0.001, "p99": 0.100, "same_top": 0.95}, 0.001, "PASS"),   # every limit met exactly passes
    ({"mean": 0.0011, "p99": 0.05, "same_top": 0.99}, 0.0011, "UNRESOLVED"),  # noise too high wins over a fail
])
def test_the_gate_rule(cand, noise_mean, verdict):
    stats = {"control": CONTROL, "noise": {"mean": noise_mean, "p99": 0.0, "same_top": 1.0}, "x": cand}
    v = dk.verdicts(stats, "control", "noise", ["x"])["x"]
    assert v["verdict"] == verdict
    assert v["mean_limit"] == pytest.approx(dk.MEAN_SHARE * CONTROL["mean"])


def test_exit_code_is_zero_only_when_every_candidate_passes(tmp_path, capsys):
    base = [[[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]]] * 3
    far = [[[0.0, 1.5, 2.0], [2.0, 1.5, 0.0]]] * 3
    b = write_logits(tmp_path / "b.bin", base)
    f = write_logits(tmp_path / "f.bin", far)
    args = ["--pair", "control", f, b, "--pair", "noise", b, b, "--control", "control", "--noise", "noise"]
    assert dk.main(args + ["--pair", "same", b, b, "--candidates", "same"]) == 0
    assert dk.main(args + ["--pair", "same", b, b, "--pair", "worse", b, f, "--candidates", "same", "worse"]) == 1
    capsys.readouterr()


def test_the_breakdown_counts_positions_that_differ_and_averages_kld_per_step(tmp_path):
    from research.speech import kld_breakdown as kb
    a = write_logits(tmp_path / "a.bin", [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]])
    b = write_logits(tmp_path / "b.bin", [[[0.0, 0.0], [0.0, math.log(3.0)]], [[0.0, 0.0], [0.0, 0.0]]])
    r = kb.breakdown(a, b)
    assert (r["positions"], r["differ"], r["share_differ"]) == (4, 1, 0.25)
    assert r["mean_kld_by_step"][0] == 0.0
    assert r["mean_kld_by_step"][1] == pytest.approx(math.log(4 / 3) / 2 / 2, rel=1e-6)   # one of two frames


def test_the_breakdown_refuses_files_of_different_frames(tmp_path):
    from research.speech import kld_breakdown as kb
    one = write_logits(tmp_path / "one.bin", [[[0.0, 1.0]]])
    two = write_logits(tmp_path / "two.bin", [[[0.0, 1.0]], [[0.0, 1.0]]])
    with pytest.raises(ValueError):
        kb.breakdown(one, two)
    with pytest.raises(ValueError):
        kb.breakdown(two, one)


@pytest.mark.parametrize("extra", [
    ["--pair", "x", "a", "b", "--candidates", "missing"],                         # a candidate without its pair
    ["--pair", "x", "a", "b", "--pair", "x", "a", "b", "--candidates", "x"],      # a tag given twice
])
def test_every_role_needs_exactly_one_pair(extra, capsys):
    args = ["--pair", "control", "a", "b", "--pair", "noise", "a", "b", "--control", "control", "--noise", "noise"]
    with pytest.raises(SystemExit) as e:
        dk.main(args + extra)
    assert e.value.code == 2
    capsys.readouterr()

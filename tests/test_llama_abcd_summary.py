"""abcd_summary.py: per setup, pass counts come from that setup's own verdicts and rows, never another setup's."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import abcd_summary  # noqa: E402


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_each_setup_counts_only_its_own_results(tmp_path):
    write(tmp_path / "abcd-he-A-verdicts.jsonl", [{"verdict": "pass"}, {"verdict": "fail"}])
    write(tmp_path / "abcd-he-B-verdicts.jsonl", [{"verdict": "pass"}, {"verdict": "pass"}])
    write(tmp_path / "abcd-math.jsonl", [{"tag": "A", "verdict": "pass"}, {"tag": "B", "verdict": "fail"},
                                         {"tag": "B", "verdict": "pass"}, {"tag": "B", "verdict": "pass"}])
    write(tmp_path / "abcd-tool.jsonl", [{"tag": "A", "scen": "opencode-delete-all", "ok": False},
                                         {"tag": "B", "scen": "opencode-delete-all", "ok": True}])
    write(tmp_path / "abcd-dec.jsonl", [{"tag": "A", "scen": "code", "tok_s": 30.0}, {"tag": "B", "scen": "code", "tok_s": 50.0}])
    out = abcd_summary.summary(str(tmp_path))
    assert out["A"]["humaneval"] == (1, 2) and out["B"]["humaneval"] == (2, 2)
    assert out["A"]["gsm8k"] == (1, 1) and out["B"]["gsm8k"] == (2, 3)
    assert out["A"]["opencode-delete-all"] == (0, 1) and out["B"]["opencode-delete-all"] == (1, 1)
    assert out["A"]["dec_code"] == 30.0 and out["B"]["dec_code"] == 50.0
    assert "| **Maths**: GSM8K pass (greedy) | 1 / 1 | 2 / 3 |" in abcd_summary.table(out)

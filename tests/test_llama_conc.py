"""conc.py: a batch's aggregate speed is all its generated tokens over its wall time; per-request speeds are summarised
separately, and failed requests are counted, not dropped silently."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import conc  # noqa: E402


def test_aggregate_is_all_tokens_over_the_batch_wall_time():
    rows = [{"predicted_n": 300, "tok_s": 40.0}, {"predicted_n": 100, "tok_s": 20.0}, {"predicted_n": 200, "tok_s": 30.0}]
    s = conc.summarize(rows, wall=10.0, errors=1)
    assert s["agg_tok_s"] == 60.0
    assert s["med_tok_s"] == 30.0 and s["min_tok_s"] == 20.0
    assert s["n"] == 3 and s["errors"] == 1


def test_a_failed_request_is_counted_and_the_others_keep_their_request_number(monkeypatch):
    def call(base, body, timeout=None):        # stand-in for the server: the "edit" request (number 1) fails
        if body["messages"] == conc.decode.messages("edit"):
            raise OSError("connection reset")
        reply = {"choices": [{"message": {"content": "ok"}, "finish_reason": "length"}],
                 "timings": {"predicted_n": 10, "predicted_per_second": 5.0}}
        return reply, 2.0
    monkeypatch.setattr(conc.decode, "call", call)
    rows, wall, errs = conc.batch("http://x", "m", 3, 16)
    assert len(errs) == 1 and errs[0].startswith("edit:")
    assert sorted((r["i"], r["scen"]) for r in rows) == [(0, "code"), (2, "chat")]

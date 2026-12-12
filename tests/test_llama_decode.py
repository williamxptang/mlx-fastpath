"""llama-server decode benchmark (research/llama_server/decode.py): prompts, records, a run against a stand-in server
that answers like llama-server's non-streamed chat completions."""
import http.server
import json
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import decode  # noqa: E402


def reply(text, **timings):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "timings": dict({"prompt_n": 30, "predicted_n": 512, "predicted_ms": 4000.0, "predicted_per_second": 128.0},
                            **timings)}


def test_record_reads_decode_speed_and_draft_acceptance():
    r = decode.row("mtp2", "chat", 1, reply("hello", draft_n=400, draft_n_accepted=300), 4.5)
    assert (r["tag"], r["scen"], r["run"], r["predicted_n"], r["tok_s"]) == ("mtp2", "chat", 1, 512, 128.0)
    assert (r["draft_n"], r["accepted"], r["accept"]) == (400, 300, 0.75)
    assert r["finish"] == "stop" and r["seconds"] == 4.5


# llama-server leaves the draft fields out when nothing was drafted
@pytest.mark.parametrize("timings", [{}, {"draft_n": 0, "draft_n_accepted": 0}])
def test_record_without_drafts_has_no_acceptance(timings):
    r = decode.row("none", "chat", 0, reply("hello", **timings), 4.0)
    assert r["accept"] is None


# the same greedy text gives the same fingerprint (drafting must not change it), other text another one
def test_record_fingerprints_the_answer_text():
    a, b, c = (decode.row("t", "chat", 0, reply(t), 1.0)["text_sha"] for t in ("same", "same", "other"))
    assert a == b != c


def test_edit_prompt_carries_the_whole_file_and_each_change_names_text_in_it(tmp_path):
    src = tmp_path / "f.py"
    src.write_text(open(decode.EDIT_SOURCE).read())
    content = decode.messages("edit", str(src), None)[-1]["content"]
    assert src.read_text() in content
    assert len(decode.EDIT_CHANGES) == 3
    for old, _new, _say in decode.EDIT_CHANGES:
        assert old in src.read_text()


def test_narrate_sends_the_newest_nar_prompt_in_the_bridge_shape(tmp_path):
    for i, text in enumerate(["older turn", "newest turn"]):
        (tmp_path / f"{i:03d}-gm-prompt.txt").write_text(text)
    msgs = decode.messages("narrate", decode.EDIT_SOURCE, str(tmp_path))
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"] == "newest turn"


class StandIn(http.server.BaseHTTPRequestHandler):
    """Answers like llama-server: /v1/models and non-streamed chat completions; records every chat body."""
    bodies = []

    def log_message(self, *a):
        pass

    def _json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        self._json({"data": [{"id": "stand-in.gguf"}]})

    def do_POST(self):
        StandIn.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self._json(reply("answer", draft_n=10, draft_n_accepted=5))


def test_run_writes_one_record_per_scenario_and_run_against_a_stand_in_server(tmp_path):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    StandIn.bodies = []
    (tmp_path / "calls").mkdir()
    (tmp_path / "calls" / "000-gm-prompt.txt").write_text("a turn")
    out = tmp_path / "run.jsonl"
    try:
        decode.main(["--url", f"http://127.0.0.1:{srv.server_port}", "--out", str(out), "--tag", "t",
                     "--scen", "chat", "narrate", "--runs", "2", "--nar-calls", str(tmp_path / "calls")])
    finally:
        srv.shutdown()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["scen"], r["run"]) for r in rows] == [("chat", 0), ("chat", 1), ("narrate", 0), ("narrate", 1)]
    assert all(r["accept"] == 0.5 for r in rows)
    sent = StandIn.bodies[0]
    assert (sent["model"], sent["max_tokens"], sent["temperature"], sent["stream"]) == ("stand-in.gguf", 512, 0.0, False)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}

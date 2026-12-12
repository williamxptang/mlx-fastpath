"""llama-server prompt-cache benchmark client (research/llama_server): parsing, scenarios, records. No real server:
the end-to-end test talks to a local stand-in that answers in llama-server's streamed format."""
import http.server
import json
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import client  # noqa: E402
import scen  # noqa: E402

DOC = scen.Doc("abcdefghij" * 40000, 2.0)   # 400k chars, 2 chars per token: 200k tokens


def sse(d):
    return "data: " + json.dumps(d)


def test_stream_ttft_is_first_piece_and_timings_come_from_the_last_chunk():
    events = [(0.10, ": keep-alive"),
              (0.20, sse({"choices": [{"delta": {"role": "assistant"}}]})),
              (0.50, sse({"choices": [{"delta": {"reasoning_content": "hm"}}]})),
              (0.70, sse({"choices": [{"delta": {"content": "Hi"}}], "timings": {"cache_n": 100, "prompt_n": 20, "prompt_ms": 1.0}})),
              (0.90, sse({"choices": [], "usage": {"prompt_tokens": 120},
                          "timings": {"cache_n": 100, "prompt_n": 20, "prompt_ms": 33.0}})),
              (0.95, "data: [DONE]")]
    res = client.parse_stream(events)
    assert res["ttft_s"] == 0.50
    assert (res["text"], res["thinking"]) == ("Hi", "hm")
    assert res["timings"] == {"cache_n": 100, "prompt_n": 20, "prompt_ms": 33.0}
    assert res["usage"] == {"prompt_tokens": 120}


def test_stream_ttft_counts_a_reply_that_is_only_a_tool_call():
    call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "read_file", "arguments": ""}}
    events = [(0.20, sse({"choices": [{"delta": {"role": "assistant", "content": None}}]})),
              (0.40, sse({"choices": [{"delta": {"tool_calls": [call]}}]})),
              (0.60, sse({"choices": [], "timings": {"cache_n": 1, "prompt_n": 2}}))]
    assert client.parse_stream(events)["ttft_s"] == 0.40


def test_stream_error_event_raises():
    with pytest.raises(RuntimeError, match="server error"):
        client.parse_stream([(0.1, sse({"error": {"message": "bad template"}}))])


def test_checkpoint_log_lines_are_read_in_llama_server_format():
    # format strings copied from tools/server/server-context.cpp (8e821c7), create_checkpoint and get_reuse
    log = "\n".join([
        "slot create_check: id  0 | task 5 | created context checkpoint 1 of 32 (pos_min = 0, pos_max = 44, n_tokens = 45, size = 18.766 MiB)",
        "slot create_check: id  0 | task 5 | created context checkpoint 2 of 32 (pos_min = 0, pos_max = 15000, n_tokens = 15001, size = 18.766 MiB)",
        "slot update_slots: id  0 | task 9 | restored context checkpoint (pos_min = 0, pos_max = 44, n_tokens = 45, n_past = 3700, size = 18.766 MiB)",
        "slot update_slots: id  0 | task 9 | erased invalidated context checkpoint (pos_min = 0, pos_max = 15000, n_tokens = 15001, n_swa = 0, pos_next = 45, size = 18.766 MiB)",
        "slot update_slots: id  0 | task 9 | prompt processing, n_tokens = 512"])
    got = client.parse_checkpoint_log(log)
    assert got["created"] == [{"n_tokens": 45, "size_mib": 18.766}, {"n_tokens": 15001, "size_mib": 18.766}]
    assert got["restored"] == [{"n_tokens": 45, "n_past": 3700, "size_mib": 18.766}]
    assert got["erased"] == 1


@pytest.mark.parametrize("cache_n, prompt_n", [(45, 15092), (15133, 4), (0, 4000)])
def test_record_counts_prompt_as_reused_plus_processed(cache_n, prompt_n):
    res = {"ttft_s": 1.23456, "text": "x", "timings": {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": 9.0}}
    r = client.row("t", "doc4k", 2, res, 3.0)
    assert r["prompt_tokens"] == cache_n + prompt_n
    assert r["reuse"] == round(cache_n / (cache_n + prompt_n), 4)
    assert (r["ttft_s"], r["seconds"], r["round"], r["scen"]) == (1.235, 3.0, 2, "doc4k")


def test_record_without_timings_has_no_counts():
    r = client.row("t", "new4k", 0, {"ttft_s": None, "text": "", "timings": None}, 1.0)
    assert (r["prompt_tokens"], r["cache_n"], r["reuse"], r["ttft_s"]) == (None, None, None, None)


def test_doc_takes_tokens_by_measured_ratio_and_refuses_past_the_end():
    assert DOC.take(10, 5) == DOC.text[20:30]
    with pytest.raises(AssertionError, match="too short"):
        DOC.take(199_999, 5)


def test_agent_calls_are_append_only():
    calls = [scen.request("agent", r, DOC, "[s]\n")["messages"] for r in range(6)]
    assert len(calls) > 1
    for prev, nxt in zip(calls, calls[1:]):
        assert len(nxt) > len(prev) and nxt[:len(prev)] == prev
    assert not any("reasoning_content" in m for m in calls[-1])
    assert any(m["role"] == "tool" for m in calls[-1]) and calls[-1][-1]["role"] in ("tool", "user")


def test_agent_replay_drops_the_previous_turns_thinking():
    calls = [scen.request("agent-replay", r, DOC, "")["messages"] for r in range(1, 6)]
    assert len(calls) > 1
    for prev, nxt in zip(calls, calls[1:]):
        thought = [m for m in prev if "reasoning_content" in m]
        assert len(thought) == 1                                     # only the newest assistant turn thinks
        stripped = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in prev]
        assert nxt[:len(prev)] != prev                              # the stored prompt is left inside the history
        assert nxt[:len(prev)] == stripped                          # ... exactly where the thinking was dropped


def test_agent_sends_tool_definitions_and_a_large_fixed_system_prompt():
    a, b = scen.request("agent", 0, DOC, "[s]\n"), scen.request("agent", 3, DOC, "[s]\n")
    assert a["tools"] == b["tools"] and len(a["tools"]) == len(scen.AGENT_TOOLS)
    assert a["messages"][0] == b["messages"][0] and len(a["messages"][0]["content"]) > 8000 * DOC.cpt


def test_nar_replay_sends_the_bridge_shape_in_file_order(tmp_path):
    for i, name in enumerate(["b-0002-gm-prompt.txt", "a-0001-gm-prompt.txt", "c-0003-aux-prompt.txt"]):
        (tmp_path / name).write_text(f"prompt {name}")
    assert scen.n_steps("nar-replay", 5, str(tmp_path)) == 2
    first = scen.request("nar-replay", 0, DOC, "[s]\n", str(tmp_path))["messages"]
    assert first == [{"role": "system", "content": "[s]\n" + scen.NAR_SYSTEM},
                     {"role": "user", "content": "prompt a-0001-gm-prompt.txt"}]


def test_new4k_rounds_share_only_the_salt_line_doc_rounds_share_the_document():
    def user(name, r):
        return scen.request(name, r, DOC, "[s]\n")["messages"][-1]["content"]
    common = os.path.commonprefix([user("new4k", 0), user("new4k", 1)])
    assert common.startswith("[s]\n") and len(common) < 40
    for name, n in [("doc4k", 4000), ("doc16k", 16000), ("doc60k", 60000)]:
        assert user(name, 0) == "[s]\n" + DOC.take(0, n) + "\n\n" + scen.QUESTIONS[0], name
        assert os.path.commonprefix([user(name, 0), user(name, 1)]).startswith("[s]\n" + DOC.take(0, n)), name


class StandIn(http.server.BaseHTTPRequestHandler):
    """Answers like llama-server: /v1/models, /tokenize (1 token per 4 chars), streamed chat completions whose
    timings reuse a fixed 7 tokens; records every chat body."""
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
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._json({"tokens": [0] * (len(body["content"]) // 4)})
        StandIn.bodies.append(body)
        n = sum(len(m["content"]) for m in body["messages"]) // 4
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for d in [{"choices": [{"delta": {"content": "ok"}}]},
                  {"choices": [], "timings": {"cache_n": 7, "prompt_n": n - 7, "prompt_ms": 5.0, "predicted_n": 1}}]:
            self.wfile.write((sse(d) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


def test_client_writes_one_record_per_call_against_a_stand_in_server(tmp_path):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    StandIn.bodies = []
    out = tmp_path / "run.jsonl"
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("word " * 50_000)          # 250k chars; x3 in load_corpus
    try:
        client.main(["--url", f"http://127.0.0.1:{srv.server_port}", "--out", str(out), "--tag", "t",
                     "--scen", "new4k", "sys", "--rounds", "2", "--gen", "3", "--salt", "[x]\n",
                     "--corpus", str(tmp_path / "notes" / "*.md")])
    finally:
        srv.shutdown()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["scen"], r["round"]) for r in rows] == [("new4k", 0), ("new4k", 1), ("sys", 0), ("sys", 1)]
    assert all(r["cache_n"] == 7 and r["checkpoints"] is None for r in rows)
    assert all(r["prompt_tokens"] > 4000 for r in rows[:2]) and all(2000 < r["prompt_tokens"] < 2100 for r in rows[2:])
    sent = StandIn.bodies[0]
    assert (sent["model"], sent["max_tokens"], sent["temperature"], sent["stream"]) == ("stand-in.gguf", 3, 0.0, True)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert "word word" in sent["messages"][0]["content"]                 # the --corpus text, not the default


# disk reads per call: sectors read on the model's disk (/proc/diskstats field 6, 512-byte sectors) and the server's
# major page faults (/proc/PID/stat field 12), as two numbers the shell prints; the record holds the differences
def test_disk_reads_are_the_difference_of_two_snapshots():
    before, after = client.parse_io("1000000 100\n"), client.parse_io("2953125 350\n")   # 1,953,125 sectors
    assert client.io_delta(before, after) == {"read_mb": 1000.0, "majflt": 250}


@pytest.mark.parametrize("text", ["", "garbage\n", None])
def test_disk_reads_unreadable_give_none(text):
    assert client.parse_io(text) is None
    assert client.io_delta(client.parse_io(text), client.parse_io("1 1\n")) is None

"""transcripts.py: readable records of every run — each distinct output once, with every call that produced it,
and HumanEval verdicts next to their task."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import transcripts  # noqa: E402


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_each_output_is_written_once_with_every_call_that_produced_it(tmp_path):
    same = "def f():\n    return 1\n"
    write(tmp_path / "x-dec.jsonl", [
        {"tag": "a", "scen": "code", "run": 0, "predicted_n": 9, "tok_s": 50.0, "text": same},
        {"tag": "b", "scen": "code", "run": 0, "predicted_n": 9, "tok_s": 51.0, "text": same},
        {"tag": "b", "scen": "chat", "run": 0, "predicted_n": 4, "tok_s": 52.0, "text": "other answer"}])
    md = transcripts.render_family("x", [str(tmp_path / "x-dec.jsonl")])
    assert md.count(same) == 1 and md.count("other answer") == 1
    assert "Produced by 2 call(s): x-dec.jsonl · a · code · 0; x-dec.jsonl · b · code · 0" in md


def test_verdicts_stand_next_to_their_task(tmp_path):
    write(tmp_path / "h-r1.jsonl", [
        {"tag": "h-r1", "task_id": "HumanEval/0", "code": "x", "text": "ok code", "predicted_n": 3, "tok_s": 40.0},
        {"tag": "h-r1", "task_id": "HumanEval/2", "code": "y", "text": "bad code", "predicted_n": 3, "tok_s": 40.0}])
    write(tmp_path / "h-r1-verdicts.jsonl", [
        {"tag": "h-r1", "task_id": "HumanEval/0", "verdict": "pass"},
        {"tag": "h-r1", "task_id": "HumanEval/2", "verdict": "fail: AssertionError"}])
    md = transcripts.render_family("h", [str(tmp_path / "h-r1.jsonl"), str(tmp_path / "h-r1-verdicts.jsonl")])
    assert "| h-r1 | HumanEval/0 | pass |" in md
    assert "| h-r1 | HumanEval/2 | fail: AssertionError |" in md


def test_an_output_containing_backticks_stays_inside_its_block():
    text = "````python\nprint(1)\n````"
    out = transcripts.block(text)
    first, last = out.splitlines()[0], out.splitlines()[-1]
    assert first == last and len(first) > 4 and text in out


def test_a_tool_call_answer_shows_its_arguments(tmp_path):
    call = {"type": "function", "function": {"name": "edit", "arguments": json.dumps({"newString": ""})}}
    write(tmp_path / "t-new.jsonl", [{"tag": "t", "scen": "delete", "run": 0, "ok": True, "text": "", "tool_calls": [call]}])
    md = transcripts.render_family("t", [str(tmp_path / "t-new.jsonl")])
    assert '"name": "edit"' in md and "newString" in md and "_(empty output)_" not in md


def test_a_graded_answer_shows_its_own_verdict_and_numbers(tmp_path):
    write(tmp_path / "m-math.jsonl", [
        {"tag": "C", "task_id": "gsm8k/494", "verdict": "fail", "extracted": "53", "gold": "21", "text": "Answer: 53"},
        {"tag": "D", "task_id": "gsm8k/494", "verdict": "pass", "extracted": "21", "gold": "21", "text": "Answer: 21"}])
    md = transcripts.render_family("m", [str(tmp_path / "m-math.jsonl")])
    assert "| C | gsm8k/494 | fail: got 53, gold 21 |" in md
    assert "| D | gsm8k/494 | pass |" in md


def test_the_maths_prompts_are_the_asked_problems_only(tmp_path):
    rows = [{"task_id": f"gsm8k/{i}", "question": f"Question number {i}?", "answer": "#### 1"} for i in range(30)]
    write(tmp_path / "g.jsonl", rows)
    md = transcripts.render_prompts(gsm8k=str(tmp_path / "g.jsonl"), every=26)
    assert "Question number 0?" in md and "Question number 26?" in md
    assert "Question number 1?" not in md and "Answer: <number>" in md


def test_batch_summary_rows_are_not_listed_as_calls(tmp_path):
    write(tmp_path / "s-conc.jsonl", [
        {"tag": "fast-np3", "scen": "code", "run": 0, "k": 2, "predicted_n": 9, "tok_s": 50.0, "text": "a call"},
        {"tag": "fast-np3", "k": 2, "rep": 0, "summary": True, "agg_tok_s": 70.0, "n": 2}])
    md = transcripts.render_family("s", [str(tmp_path / "s-conc.jsonl")])
    assert "(1 calls)" in md and "_(empty output)_" not in md

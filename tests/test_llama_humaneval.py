"""HumanEval harness for llama-server (research/llama_server/he.py): code extraction and the test verdicts."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import he  # noqa: E402

PROBLEM = {"task_id": "T/0", "prompt": "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n", "entry_point": "add",
           "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n"}


@pytest.mark.parametrize("text, code", [
    ("Here:\n```python\ndef add(a, b):\n    return a + b\n```\nDone.", "def add(a, b):\n    return a + b\n"),
    ("```python\nx = 1\n```\n```python\ndef add(a, b):\n    return a + b\n```", "def add(a, b):\n    return a + b\n"),
    ("```\ndef add(a, b):\n    return a + b\n```", "def add(a, b):\n    return a + b\n"),
    ("def add(a, b):\n    return a + b", "def add(a, b):\n    return a + b"),
])
def test_code_is_the_last_fenced_block_or_the_whole_reply(text, code):
    assert he.extract_code(text) == code


@pytest.mark.parametrize("code, verdict", [
    ("def add(a, b):\n    return a + b\n", "pass"),
    ("def add(a, b):\n    return a - b\n", "fail"),
    ("def add(a, b):\n    while True:\n        pass\n", "timeout"),
    ("def add(a, b) return\n", "fail"),
])
def test_verdict_comes_from_running_the_problem_tests(code, verdict, tmp_path):
    assert he.run_tests(PROBLEM, code, timeout=2, workdir=str(tmp_path)) == verdict


# sampled rounds: the request carries the round's sampling settings and seed; greedy leaves the seed out
@pytest.mark.parametrize("temperature, seed, want", [
    (0.7, 2, {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 2}),
    (0.0, None, {"temperature": 0.0}),
])
def test_request_carries_the_rounds_sampling(temperature, seed, want):
    body = he.request_body("def f():\n", "m.gguf", 768, temperature, seed)
    assert {k: body[k] for k in want} == want
    assert body["stream"] is False and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert ("seed" in body) == (seed is not None)


def test_request_passes_the_models_own_thinking_switch():
    # Inkling-2-Mini ignores enable_thinking and thinks unless its template gets reasoning_effort
    kw = {"enable_thinking": False, "reasoning_effort": "none"}
    assert he.request_body("def f():\n", "m.gguf", 768, kwargs=kw)["chat_template_kwargs"] == kw


# LiveCodeBench: hidden tests are base64 + zlib + pickle; only plain data may come out of the pickle
def test_hidden_tests_decode_plain_data_only():
    import base64, pickle, zlib
    good = base64.b64encode(zlib.compress(pickle.dumps('[{"input": "1", "output": "2", "testtype": "stdin"}]')))
    assert he.decode_private(good.decode()) == [{"input": "1", "output": "2", "testtype": "stdin"}]
    evil = base64.b64encode(zlib.compress(pickle.dumps(print)))      # a pickle that names a function
    with pytest.raises(Exception):
        he.decode_private(evil.decode())


STDIN = {"task_id": "abc/1", "kind": "stdin", "tests": [{"input": "2 3\n", "output": "5\n"}, {"input": "10 -4\n", "output": "6"}]}
FUNC = {"task_id": "lc/1", "kind": "functional", "func_name": "add",
        "tests": [{"input": "2\n3", "output": "5"}, {"input": "[1, 2]\n[3]", "output": "[1, 2, 3]"}]}


@pytest.mark.parametrize("problem, code, verdict", [
    (STDIN, "a, b = map(int, input().split())\nprint(a + b)\n", "pass"),
    (STDIN, "a, b = map(int, input().split())\nprint(a - b)\n", "fail"),
    (STDIN, "while True:\n    pass\n", "timeout"),
    (FUNC, "class Solution:\n    def add(self, a, b):\n        return a + b\n", "pass"),
    (FUNC, "class Solution:\n    def add(self, a, b):\n        return a\n", "fail"),
])
def test_livecodebench_verdict_needs_every_test_to_pass(problem, code, verdict, tmp_path):
    assert he.run_lcb(problem, code, timeout=2, workdir=str(tmp_path)) == verdict


@pytest.mark.parametrize("got, want, same", [
    ("5\n", "5", True), ("1 2\n3\n", "1 2 3", True), ("0.3333333333\n", "0.333333333333", True),
    ("6", "5", False), ("Yes", "yes", False),
])
def test_stdin_output_compares_tokens_with_float_tolerance(got, want, same):
    assert he.same_output(got, want) == same

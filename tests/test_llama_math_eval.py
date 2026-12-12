"""math_eval.py grading: the number after the last "Answer:" (else the last number) against the GSM8K gold number."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "research", "llama_server"))
import math_eval  # noqa: E402


@pytest.mark.parametrize("text, want", [
    ("2 + 2 = 4, so 18 - 4 = 14.\nAnswer: 14", "14"),
    ("First 3 eggs... Answer: 10 is wrong, recheck.\nAnswer: **$1,200**", "1200"),   # last Answer wins, $ , ** ok
    ("The total is 7.50 dollars.", "7.5"),                                            # no Answer line: last number
    ("Answer: 3.0", "3"),
    ("no numbers here", None),
])
def test_the_graded_number_is_the_final_answer(text, want):
    assert math_eval.extract(text) == want


def test_gold_is_the_number_after_the_marks():
    assert math_eval.gold("She pays 9*2=18 a day.\n#### 1,018") == "1018"

"""trace_summary.py reads ggml's per-call CUDA-graph trace: a call counts as launched as a CUDA graph exactly when the
graph did not change since the last call with its key, including the call that completes warm-up; changed calls are
grouped by their first changed node; a log without trace lines is refused."""
import pytest

from research.speech import trace_summary as ts

LOG = """TRACE key=0xa nodes=50 warm=0 changed=1 diff=-1 op=-
TRACE key=0xa nodes=50 warm=0 changed=0 diff=-1 op=-
TRACE key=0xa nodes=50 warm=1 changed=0 diff=-1 op=-
TRACE key=0xb nodes=9 warm=0 changed=1 diff=-1 op=-
TRACE key=0xb nodes=9 warm=0 changed=1 diff=7 op=VIEW
TRACE key=0xc nodes=9 warm=0 changed=1 diff=7 op=VIEW
counts: 7 graph computes, 9 GPU reads over 3 frames (2.33 / 3.00 per frame)
"""


def test_unchanged_calls_are_launched_including_the_one_that_completes_warm_up():
    sizes, frames = ts.summarize(LOG)
    assert frames == 3
    assert (sizes[50]["calls"], sizes[50]["launched"], sizes[50]["changed"]) == (3, 2, 1)
    assert (sizes[9]["calls"], sizes[9]["launched"], sizes[9]["changed"]) == (3, 0, 3)


def test_changed_calls_are_grouped_by_first_changed_node_and_keys_counted():
    sizes, _ = ts.summarize(LOG)
    assert sizes[9]["first_diff"] == {"node 7 VIEW": 2, "none compared": 1}
    assert len(sizes[9]["keys"]) == 2


def test_a_log_without_trace_lines_is_refused():
    with pytest.raises(ValueError):
        ts.summarize("counts: 1 graph computes, 1 GPU reads over 1 frames (1.00 / 1.00 per frame)\n")

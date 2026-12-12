"""sleep_probe.py's summary of a GPU hand-over with --sleep-mode context: the wake's cost is the answer after the wake
minus the same answer awake, and the conversation counts as kept when the server reused as much of the prompt as it
did awake. Whether the answer is the same is reported apart: on Qwen4 the MoE cache starts empty after a wake."""
import pytest

from research.llama_server import sleep_probe as sp


def rows(after_cache_n=35990, after_content="same", after_s=3.5, awake_s=2.0):
    def r(step, **kw):
        return {"step": step, "status": 200, "seconds": 1.0, "prompt_s": 0.5, "tok_s": 60.0, "cache_n": 35990,
                "content": "same", **kw}
    return [
        r("first", prompt_s=40.0, cache_n=0),
        r("again-awake", seconds=awake_s),
        r("sleep", gpu_mib_awake=7300, gpu_mib_asleep=2700),
        r("hog", fits=True),
        r("after-wake", seconds=after_s, cache_n=after_cache_n, content=after_content, tok_s=45.0),
        r("warm"),
        r("no-room", status=503, seconds=10.6),
        r("after-no-room"),
    ]


def test_the_wake_cost_is_the_answer_after_the_wake_minus_the_same_answer_awake():
    s = sp.summary(rows(after_s=3.5, awake_s=2.0))
    assert s["wake_cost_s"] == pytest.approx(s["wake_and_answer_s"] - s["same_prompt_awake_s"])
    assert s["wake_cost_s"] == pytest.approx(1.5)


@pytest.mark.parametrize("after_cache_n, kept", [
    (35990, True),
    (0, False),          # the prompt was read again: the sleep lost the conversation
    (35000, False),      # only part of it came back
])
def test_the_conversation_is_kept_only_when_the_wake_reuses_as_much_as_the_server_did_awake(after_cache_n, kept):
    assert sp.summary(rows(after_cache_n=after_cache_n))["conversation_kept"] is kept


def test_an_answer_that_differs_after_the_wake_is_reported_beside_the_kept_conversation():
    # Qwen4's MoE cache starts empty after a wake: other rounding, so greedy text can differ while the state is kept
    s = sp.summary(rows(after_content="other"))
    assert s["conversation_kept"] is True
    assert s["same_answer_as_awake"] is False


def test_the_summary_carries_the_hand_over_figures_of_their_steps():
    s = sp.summary(rows())
    assert (s["gpu_mib_awake"], s["gpu_mib_asleep"], s["breeze_fits"]) == (7300, 2700, True)
    assert (s["prefill_cold_s"], s["tok_s_first_after_wake"], s["no_room_status"]) == (40.0, 45.0, 503)

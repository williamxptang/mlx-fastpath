"""breeze_roundtrip.py's verdict: a tag's pooled character error rate against the base's plus the larger of half a point
and the spread of the base's own runs (Breeze is not repeatable at a fixed seed, so equal audio cannot be the test);
and which wav files it reads."""
import pytest

from research.speech import breeze_roundtrip as br


def row(tag, run, err, chars=100, text="en-short"):
    return {"tag": tag, "run": run, "voice": "rose", "text": text, "char_err": err, "ref_chars": chars}


@pytest.mark.parametrize("stem, parsed", [
    ("base-rose-en-short-0", ("base", "rose", "en-short", 0)),
    ("attn-tom-zh-long-2", ("attn", "tom", "zh-long", 2)),
    ("a+b-rose-mixed-1", ("a+b", "rose", "mixed", 1)),
    ("base-rose-en-short", None),          # no run number
    ("notes-0", None),
])
def test_only_breeze_timings_samples_are_read(stem, parsed):
    assert br.parse_name(stem) == parsed


def test_the_error_rate_pools_characters_not_samples():
    assert br.cer([row("b", 0, 1, chars=10), row("b", 0, 0, chars=90)]) == pytest.approx(0.01)


def test_a_tag_within_the_bases_spread_passes_and_one_beyond_fails():
    # base runs at 2 % and 4 %: spread 2 points, wider than half a point, so the limit is 3 % + 2 % = 5 %
    rows = [row("base", 0, 20, 1000), row("base", 1, 40, 1000), row("ok", 0, 48, 1000), row("ok", 1, 48, 1000),
            row("worse", 0, 52, 1000), row("worse", 1, 52, 1000)]
    v = br.verdicts(rows)
    assert v["base"]["cer"] == pytest.approx(0.03) and v["base"]["limit"] == pytest.approx(0.05)    # ok at 4.8 %
    assert v["ok"]["passes"] is True
    assert v["worse"]["passes"] is False


def test_a_steady_base_still_allows_half_a_point():
    rows = [row("base", 0, 20, 1000), row("base", 1, 20, 1000), row("near", 0, 22, 1000), row("near", 1, 22, 1000),
            row("far", 0, 28, 1000), row("far", 1, 28, 1000)]
    v = br.verdicts(rows)
    assert v["near"]["passes"] is True      # 2.2 % <= 2 % + 0.5
    assert v["far"]["passes"] is False      # 2.8 % > 2.5 %


def test_without_base_rows_there_is_no_verdict():
    with pytest.raises(ValueError):
        br.verdicts([row("attn", 0, 1)])


def sample(tag, voice, text, run, err=0, chars=100):
    return {"tag": tag, "voice": voice, "text": text, "run": run, "char_err": err, "ref_chars": chars}


def test_a_tag_with_a_sample_the_base_lacks_fails():
    rows = [sample("base", "rose", "en-short", 0, 0), sample("more", "rose", "en-short", 0, 0),
            sample("more", "rose", "en-long", 0, 0)]
    assert br.verdicts(rows)["more"]["passes"] is False


def test_the_tool_finds_the_texts_next_to_it_when_run_isolated():
    # run-breeze-quality.sh starts it with python -I, which leaves the tool's own folder off sys.path
    import subprocess, sys
    code = ("import importlib.util; s = importlib.util.spec_from_file_location('br', %r); m = importlib.util.module_from_spec(s); "
            "s.loader.exec_module(m); print(sorted(m.our_texts()))" % br.__file__)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd="/")
    assert out.returncode == 0, out.stderr
    assert "en-long" in out.stdout and "zh-long" in out.stdout


def test_a_tag_missing_a_sample_of_the_base_fails_even_with_a_lower_error_rate():
    # without its hard text, a tag would pool a lower CER over an easier mix
    rows = [sample("base", "rose", "en-short", 0, 0), sample("base", "rose", "mixed", 0, 30),
            sample("easy", "rose", "en-short", 0, 0)]
    v = br.verdicts(rows)
    assert v["easy"]["cer"] < v["base"]["cer"]
    assert v["easy"]["same_samples_as_base"] is False and v["easy"]["passes"] is False


def test_the_exit_code_fails_when_any_tag_fails_the_rule():
    assert br.exit_code({"base": {"passes": True}, "attn": {"passes": True}}) == 0
    assert br.exit_code({"base": {"passes": True}, "attn": {"passes": False}}) == 1


def test_sigterm_runs_the_cleanup_that_stops_the_asr_server():
    # timeout(1) sends SIGTERM; without the handler Python dies there and the finally (the server's stop) never runs
    import signal, subprocess, sys, time
    code = ("import importlib.util, time; s = importlib.util.spec_from_file_location('br', %r); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); m.exit_on_sigterm()\n"
            "try:\n    print('ready', flush=True); time.sleep(30)\nfinally:\n    print('cleaned up', flush=True)" % br.__file__)
    p = subprocess.Popen([sys.executable, "-I", "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=10)
    assert "cleaned up" in out and p.returncode == 128 + signal.SIGTERM


def test_an_expected_tag_without_any_samples_fails():
    # every run of the candidate failed: nothing to pool, and the gate must not read that as a pass
    v = br.verdicts([sample("base", "rose", "en-short", 0, 0)], expect=["base", "attn"])
    assert v["attn"]["passes"] is False and v["attn"]["samples"] == 0
    assert br.exit_code(v) == 1

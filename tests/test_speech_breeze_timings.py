"""breeze_timings.py reads breeze-cli's --timings breakdown (Breeze-TTS-2.cpp apps/cli/main.cpp): every stage's total,
the per-frame figure where the CLI prints one, the frame and audio counts, and the first-audio time; output without
the breakdown is refused rather than recorded as zeros."""
import pytest

from research.speech import breeze_timings as bt

# printed the way apps/cli/main.cpp formats it (%8.1f ms, %.2f ms/frame)
OUTPUT = """generated 43.76 s
time to first audio 412 ms over 9 flushes
  reference encode     120.4 ms
  prompt build          35.0 ms
  backbone prefill     210.7 ms
  first vocoder         18.2 ms  (1 frames)
  backbone decode    12000.5 ms  (21.94 ms/frame)
  depth decode        6500.0 ms  (11.88 ms/frame)
  vocoder             2100.3 ms  (3.84 ms/frame)
  547 frames, 43.76 s audio
wrote out.wav (43.76 s)
"""


def test_every_stage_of_the_breakdown_is_read_with_its_per_frame_figure():
    row = bt.parse_timings(OUTPUT)
    assert row["backbone_decode_ms"] == 12000.5 and row["backbone_decode_ms_per_frame"] == 21.94
    assert row["depth_decode_ms"] == 6500.0 and row["depth_decode_ms_per_frame"] == 11.88
    assert row["vocoder_ms"] == 2100.3 and row["vocoder_ms_per_frame"] == 3.84
    assert (row["reference_encode_ms"], row["prompt_build_ms"], row["backbone_prefill_ms"]) == (120.4, 35.0, 210.7)
    assert (row["frames"], row["audio_s"], row["first_audio_ms"], row["flushes"]) == (547, 43.76, 412, 9)


def test_a_stage_without_a_per_frame_figure_has_only_its_total():
    row = bt.parse_timings(OUTPUT)
    assert "prompt_build_ms_per_frame" not in row


@pytest.mark.parametrize("text", [
    "error: failed to load model\n",                      # the run failed
    "  547 frames, 43.76 s audio\n",                      # counts without the stage lines
])
def test_output_without_the_breakdown_is_refused(text):
    with pytest.raises(ValueError):
        bt.parse_timings(text)


@pytest.mark.parametrize("text_key, capped", [("en-long", True), ("en-short", False), ("zh-short", False)])
def test_only_long_texts_get_readaloud_app_frame_cap_and_no_splitting(tmp_path, text_key, capped):
    (tmp_path / "en-gb-rose.txt").write_text("a reference\n  sentence\n", encoding="utf-8")
    cmd = bt.command("breeze-cli", "m.gguf", tmp_path, "rose", text_key, "o.wav")
    assert ("--max-new" in cmd and "--split-chars" in cmd) is capped
    assert cmd[cmd.index("--ref-text") + 1] == "a reference sentence"    # the reference text on one line
    assert cmd[cmd.index("--seed") + 1] == "42" and "--timings" in cmd


def test_a_cfg_scale_is_passed_only_when_given(tmp_path):
    (tmp_path / "en-gb-rose.txt").write_text("a reference\n", encoding="utf-8")
    plain = bt.command("breeze-cli", "m.gguf", tmp_path, "rose", "en-short", "o.wav")
    guided = bt.command("breeze-cli", "m.gguf", tmp_path, "rose", "en-short", "o.wav", 2.0)
    assert "--cfg-scale" not in plain
    assert guided[guided.index("--cfg-scale") + 1] == "2.0"


# breeze_timings.main() against a stand-in breeze-cli (a shell script), so its failure paths run without a GPU
FAKE = """#!/bin/bash
echo $$ > "$(dirname "$0")/pid"
case "$FAKE_MODE" in
  ok)      printf '  backbone decode   700.0 ms  (7.00 ms/frame)\\n  depth decode   2000.0 ms  (20.00 ms/frame)\\n  vocoder   150.0 ms  (1.50 ms/frame)\\n  100 frames, 8.00 s audio\\n' ;;
  nostage) printf '  backbone decode   700.0 ms  (7.00 ms/frame)\\n  vocoder   150.0 ms  (1.50 ms/frame)\\n  100 frames, 8.00 s audio\\n' ;;
  fail)    echo "error: failed to load model" >&2; exit 3 ;;
  hang)    exec sleep 30 ;;
esac
"""


def run_main(tmp_path, mode, timeout=60):
    import subprocess, sys
    cli = tmp_path / "breeze-cli"
    cli.write_text(FAKE)
    cli.chmod(0o755)
    (tmp_path / "en-gb-rose.txt").write_text("ref", encoding="utf-8")
    (tmp_path / "human[Tom].txt").write_text("ref", encoding="utf-8")
    out = tmp_path / "rows.jsonl"
    args = [sys.executable, "-I", bt.__file__, "--cli", str(cli), "--gguf", "m.gguf", "--voices", str(tmp_path),
            "--out", str(out), "--tag", "t", "--texts", "en-short", "--runs", "1", "--wav-dir", str(tmp_path),
            "--timeout", str(timeout)]
    env = {"FAKE_MODE": mode, "PATH": "/usr/bin:/bin"}
    return subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True), out


def rows_of(out):
    import json
    return [json.loads(l) for l in out.read_text().splitlines()]


def test_a_run_with_the_breakdown_is_recorded_with_its_rate(tmp_path):
    p, out = run_main(tmp_path, "ok")
    p.communicate(timeout=60)
    rows = rows_of(out)
    assert len(rows) == 2 and all("error" not in r for r in rows)
    assert rows[0]["depth_decode_ms_per_frame"] == 20.0 and rows[0]["rtf_decode"] == round(8000 / 2850, 2)


@pytest.mark.parametrize("mode, error", [
    ("fail", "exited with 3"),          # breeze-cli failed
    ("nostage", "depth_decode_ms"),     # a breakdown without the depth decoder's line
])
def test_a_failed_or_incomplete_run_is_an_error_row_not_a_crash(tmp_path, mode, error):
    p, out = run_main(tmp_path, mode)
    p.communicate(timeout=60)
    assert p.returncode == 0                     # the run goes on to the next sample
    rows = rows_of(out)
    assert len(rows) == 2 and all(error in r.get("error", "") for r in rows)


def test_a_run_over_its_time_is_an_error_row(tmp_path):
    p, out = run_main(tmp_path, "hang", timeout=1)
    p.communicate(timeout=60)
    rows = rows_of(out)
    assert len(rows) == 2 and all(r.get("error") == "timed out" for r in rows)


def test_sigterm_stops_the_breeze_cli_it_waits_for(tmp_path):
    # timeout(1) in the run scripts sends SIGTERM; the GPU job must not be left running
    import os, signal, time
    p, out = run_main(tmp_path, "hang")
    pid_file = tmp_path / "pid"
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        time.sleep(0.1)
    child = int(pid_file.read_text())
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=30)
    time.sleep(0.2)
    try:
        os.kill(child, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive

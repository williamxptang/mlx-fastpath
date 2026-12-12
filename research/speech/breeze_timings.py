"""Where a Breeze-TTS-2.cpp frame's time goes (Plan 4 part D2): runs breeze-cli with `--timings` on the read-aloud app's bench
voices and texts (the same command as the read-aloud app's tts_bench.py: seed 42, long texts with --max-new 1100
--split-chars 0) and writes one JSON row per run with the CLI's stage breakdown: backbone, depth decoder and vocoder
ms per frame, first audio, prefill, and the real-time factor. Runs on PC-02.

usage: python3 -I breeze_timings.py --cli <breeze-cli> --gguf <model.gguf> --voices <dir> --out runs.jsonl \
           --tag base [--texts en-short en-long] [--runs 3] [--wav-dir <dir>]
"""
import argparse
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

# the read-aloud app's tts_bench.py (the read-aloud app's own notes): the voices and the texts its numbers are for
VOICE = {"rose": "en-gb-rose", "tom": "human[Tom]"}
TEXTS = {
    "en-short": "The kettle has just boiled, so pour yourself a cup and tell me how your day went.",
    "zh-short": "今天的天气很好，我们吃完午饭以后一起去公园散步吧。",
    "mixed": '我明天早上要去 office 开会，记得帮我 book 一间 meeting room，十点开始。',
    "en-long": ("Every morning the old harbour wakes up slowly. First the gulls start their arguments over the fishing "
                "boats, then the bakery on the corner opens its shutters and the smell of warm bread drifts down to the "
                "water. By seven the ferry has made its first crossing, carrying a handful of sleepy workers and one "
                "very determined cyclist who never misses a day. The harbour master walks the length of the pier, "
                "checking the ropes and nodding to the people he has known for thirty years. Nobody hurries here. The "
                "tide sets the pace, and everyone has learned to listen to it. When the fog rolls in, the lighthouse "
                "keeps its patient rhythm, and the town waits until the sun burns through and the colours come back "
                "to the painted houses along the shore."),
    "zh-long": '每天早上，老港口都是慢慢醒来的。先是海鸥在渔船上空吵个不停，接着街角的面包店拉开铁门，刚出炉的面包香一路飘到水边。七点钟，渡轮完成第一趟航行，载着几个还没睡醒的上班族，还有一位风雨无阻、每天都来的骑车人。港务长沿着码头慢慢走，检查每一根缆绳，向认识了三十年的老朋友点头打招呼。这里没有人着急，潮水决定一切的节奏，大家早就学会了听它的安排。起雾的时候，灯塔依旧不紧不慢地闪着光，整个小镇静静等待，直到太阳把雾驱散，岸边那些彩色的房子重新亮起来。',
}

# lines of breeze-cli --timings (apps/cli/main.cpp): "  backbone decode   1234.5 ms  (12.34 ms/frame)"
STAGE = re.compile(r"^\s*(reference encode|prompt build|backbone prefill|first vocoder|backbone decode|depth decode|"
                   r"vocoder)\s+([\d.]+) ms(?:\s+\(([\d.]+) ms/frame\))?", re.M)
FIRST = re.compile(r"time to first audio (\d+) ms over (\d+) flushes")
FRAMES = re.compile(r"(\d+) frames, ([\d.]+) s audio")


def parse_timings(text):
    """the stage breakdown of one breeze-cli --timings run; raises if the run printed none"""
    row = {}
    for name, total, per_frame in STAGE.findall(text):
        key = name.replace(" ", "_")
        row[key + "_ms"] = float(total)
        if per_frame:
            row[key + "_ms_per_frame"] = float(per_frame)
    first, frames = FIRST.search(text), FRAMES.search(text)
    if not row or not frames:
        raise ValueError("no --timings breakdown in the output")
    row["frames"], row["audio_s"] = int(frames.group(1)), float(frames.group(2))
    if first:
        row["first_audio_ms"], row["flushes"] = int(first.group(1)), int(first.group(2))
    return row


def command(cli, gguf, voices, voice, text_key, wav, cfg_scale=None):
    ref = " ".join((voices / f"{VOICE[voice]}.txt").read_text(encoding="utf-8").split())
    cmd = [str(cli), str(gguf), "--text", TEXTS[text_key], "--ref-audio", str(voices / f"{VOICE[voice]}.wav"),
           "--ref-text", ref, "--seed", "42", "--timings", "--output", str(wav)]
    if text_key.endswith("long"):
        cmd += ["--max-new", "1100", "--split-chars", "0"]
    if cfg_scale is not None:   # breeze-cli's default is 1.0: no CFG, one row per frame
        cmd += ["--cfg-scale", str(cfg_scale)]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True, type=Path)
    ap.add_argument("--gguf", required=True, type=Path)
    ap.add_argument("--voices", required=True, type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--texts", nargs="+", default=["en-short", "en-long"], choices=list(TEXTS))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--wav-dir", type=Path, default=Path("."))
    ap.add_argument("--timeout", type=float, default=900, help="seconds one breeze-cli run may take")
    ap.add_argument("--cfg-scale", type=float, default=None, help="passed to breeze-cli (default: its own, 1.0)")
    a = ap.parse_args(argv)
    # timeout(1) sends SIGTERM: as an exception it lets subprocess.run kill the breeze-cli it waits for (on the GPU)
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    a.wav_dir.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as out:
        for run in range(a.runs):
            for voice in VOICE:
                for key in a.texts:
                    wav = a.wav_dir / f"{a.tag}-{voice}-{key}-{run}.wav"
                    t0 = time.perf_counter()
                    try:
                        p = subprocess.run(command(a.cli, a.gguf, a.voices, voice, key, wav, a.cfg_scale),
                                           capture_output=True, text=True, timeout=a.timeout)
                    except subprocess.TimeoutExpired:
                        row = {"tag": a.tag, "run": run, "voice": voice, "text": key, "rc": None,
                               "wall_s": round(time.perf_counter() - t0, 2), "wav": str(wav), "error": "timed out"}
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        continue
                    wall = time.perf_counter() - t0
                    row = {"tag": a.tag, "run": run, "voice": voice, "text": key, "rc": p.returncode,
                           "wall_s": round(wall, 2), "wav": str(wav)}
                    try:
                        if p.returncode != 0:
                            raise ValueError(f"breeze-cli exited with {p.returncode}")
                        row.update(parse_timings(p.stdout))
                        gen_ms = row["backbone_decode_ms"] + row["depth_decode_ms"] + row["vocoder_ms"]
                        row["rtf_decode"] = round(row["audio_s"] * 1000 / gen_ms, 2) if gen_ms else None  # audio over decode time only
                    except (ValueError, KeyError) as e:    # no breakdown, or one without a stage
                        row["error"] = f"{e}: {p.stderr[-300:]}"
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

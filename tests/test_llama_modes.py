"""qwen4-server modes run what was measured, on the measured binary and model file: fast is setup D of the A/B/C/D
eval (run-qwen4-abcd.sh) at 3 slots and lite (called medium until v0.4.29) is setup D without pinning at 4 slots, the
slot test's fast-np3 and lean-np4 (run-qwen4-slots.sh), plus the expert lock of run-qwen4-medium.sh. A mode cannot
drift from what was measured. Where the file lives is not part of a setup: the models moved from the EVO to the Sabrent
NVMe and then from "AI Staging" into the models folder (owner, 2026-12-09), so a model is compared by the file it is, as
named in the models folder."""
import os
import re
import shlex
import subprocess

D = os.path.join(os.path.dirname(__file__), "..", "research", "llama_server")
MODELS = "<pc>/Sabrent/AI/LLM/"   # models (owner, 2026-12-09); "AI Staging" holds code, adapters, tests, tmp models
# a model's folder in "AI Staging" (where the earlier runs read it) -> its folder below MODELS
MOVED = {"Qwen4-35B-A3B/UD-Q4_K_XL-mtp1207/": "Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/"}
MODES = ("fast", "lite")    # owner 2026-12-09: "remove the lean, and rename medium to be 'lite'"
# the llama.cpp checkout and its builds moved with the install (2026-12-09): a binary is compared by its path below
# the checkout, the same build wherever the checkout lives
CHECKOUTS = ("/opt/llama/llama.cpp/", "<pc>/EVO/llama.cpp/source/")


def built(path):
    """a binary of the llama.cpp checkout, named by its path below it"""
    root = next((c for c in CHECKOUTS if path.startswith(c)), None)
    assert root, f"{path} is not in a llama.cpp checkout"
    return path[len(root):]


def staged(path):
    """the model file, named by its path below MODELS (a file still under a drive's "AI Staging" through MOVED)"""
    if path.startswith(MODELS):
        return path[len(MODELS):]
    m = re.match(r"^<pc>/[^/]+/AI Staging/(.+/)([^/]+)$", path)
    assert m and m.group(1) in MOVED, f"{path} is neither in the models folder nor a moved staging model"
    return MOVED[m.group(1)] + m.group(2)


def flags(tokens):
    """Flag -> list of values ('' for a switch), order of flags ignored, port left out (the eval ran on :8081)."""
    out = {}
    i = 0
    while i < len(tokens):
        t = tokens[i]
        has_value = i + 1 < len(tokens) and not tokens[i + 1].startswith("-")
        v = tokens[i + 1] if has_value else ""
        if t != "--port":
            out.setdefault(t, []).append(v)
        i += 2 if has_value else 1
    return out


def eval_setup(s):
    src = open(os.path.join(D, "run-qwen4-abcd.sh")).read()
    arr = lambda name: shlex.split(re.search(rf"^{name}=\((.*?)\)", src, re.M).group(1))
    args = shlex.split(re.search(rf'^ARGS\[{s}\]="(.*?)"', src, re.M).group(1))
    binary = re.search(rf"^BIN\[{s}\]=(\S+);", src, re.M).group(1)
    model = {"$OLD": "OLD", "$NEW": "NEW"}[re.search(rf"MODEL\[{s}\]=(\S+)", src, re.M).group(1)]
    model = re.search(rf'^{model}="(.*?)"', src, re.M).group(1)
    return built(binary), staged(model), flags(arr("COMMON") + arr("FP") + args)


def script(name):
    return open(os.path.join(D, f"qwen4-{name}.sh")).read()


def served(name):
    """binary, model path as written, flags of a mode's exec line"""
    src = script(name)
    line = re.search(r"^exec (.*?)\"\$@\"", src.replace("\\\n", " "), re.M | re.S).group(1)
    toks = shlex.split(line)
    assert toks[1] == "-m"
    model = toks[2]
    if model == "$M":                                   # the model path set once at the top of the script
        model = re.search(r'^M="(.*?)"$', src, re.M).group(1)
    return toks[0], model, flags(toks[3:])


def mode(name):
    binary, model, f = served(name)
    return built(binary), staged(model), f


def with_flags(setup, **changes):
    binary, model, f = setup
    f = dict(f)
    for flag, value in changes.items():
        f[flag] = [value]
    return binary, model, f


def evaluated_model():
    """the model file of the full eval both modes serve (run-qwen4-iq4-eval.sh: setup D's flags, owner 2026-12-09:
    "Switch to XS, but keep XL in ai folder as backup")"""
    src = open(os.path.join(D, "run-qwen4-iq4-eval.sh")).read()
    return staged(re.search(r'^IQ4="(.*?)"$', src, re.M).group(1))


def on_evaluated_model(setup):
    binary, _, f = setup
    return binary, evaluated_model(), f


def test_each_mode_runs_the_setup_it_was_measured_as():
    assert mode("fast") == with_flags(on_evaluated_model(eval_setup("D")), **{"-np": "3"})
    assert mode("lite") == with_flags(on_evaluated_model(eval_setup("D")), **{"-np": "4", "--load-mode": "mmap"})


def test_lite_locks_experts_of_the_file_it_serves_with_direct_io_off():
    # the lock only helps if it holds pages of the served file; with direct I/O on, the MoE cache reads past them
    src = script("lite")
    assert re.search(r'^exec \S+ -m "\$M"', src, re.M)
    assert re.search(r'expert_lock\.py lock --gguf "\$M" --pairs "\$PAIRS"', src)
    assert re.search(r"^export LLAMA_MOE_CACHE_DIRECT_IO=\$\{LLAMA_MOE_CACHE_DIRECT_IO:-0\}$", src, re.M)


def mode_start():
    """qwen4-mode's systemd-run line, the one start of every mode"""
    src = open(os.path.join(D, "qwen4-mode")).read().replace("\\\n", " ")
    return re.search(r"^sudo systemd-run .*?\"\$S\"", src, re.M | re.S).group(0)


def test_qwen4_mode_lets_a_mode_that_locks_memory_lock_it():
    lockers = [m for m in MODES if "expert_lock.py" in script(m)]
    assert lockers, "at least one mode locks experts"
    assert "-p LimitMEMLOCK=infinity" in mode_start()


def test_every_mode_serves_its_model_from_the_models_folder():
    for name in MODES:
        assert served(name)[1].startswith(MODELS), name


def test_lite_pressure_run_measures_the_file_lite_serves_on_its_own_disk(tmp_path):
    src = open(os.path.join(D, "run-qwen4-medium.sh")).read()
    lines = "\n".join(re.search(rf"^{v}=.*$", src, re.M).group(0) for v in ("B", "LITE", "MODEL"))   # run as written
    bench = tmp_path / "AI Staging" / "fp-bench"            # the bench folder: a copy of these scripts, a path with a space

    def model_run_reads(lite_src, name="qwen4-lite.sh", env=None):
        bench.mkdir(parents=True, exist_ok=True)
        (bench / name).write_text(lite_src)
        shell_env = {k: v for k, v in os.environ.items() if k != "LITE"}
        shell_env.update(FP_BENCH=str(bench), **(env or {}))
        return subprocess.run(["bash", "-c", lines + '\necho "$MODEL"'], capture_output=True, text=True, check=True,
                              env=shell_env).stdout.strip()

    assert model_run_reads(script("lite")) == served("lite")[1]
    other = "<pc>/Elsewhere/AI Staging/other.gguf"     # the run follows lite's file, wherever it is
    assert model_run_reads(re.sub(r'^M=".*"$', f'M="{other}"', script("lite"), flags=re.M)) == other
    other_script = str(bench / "qwen4-lite-d.sh")     # and the script $LITE names
    assert model_run_reads(re.sub(r'^M=".*"$', 'M="/d.gguf"', script("lite"), flags=re.M), "qwen4-lite-d.sh",
                           {"LITE": other_script}) == "/d.gguf"
    assert "/sys/block/$DISK/stat" in src and not re.search(r"/sys/block/sd[a-z]", src)
    assert re.search(r'^DISK=\$\(lsblk -no PKNAME "\$\(findmnt -no SOURCE --target "\$MODEL"\)"\)$', src, re.M)


def test_qwen4_mode_offers_exactly_the_modes_and_each_has_its_script():
    src = open(os.path.join(D, "qwen4-mode")).read()
    accepted = re.search(r"^  ([a-z|]+)\) S=\S+/qwen4-\$1\.sh;;$", src, re.M).group(1).split("|")
    usage = re.search(r"^# usage: qwen4-mode (.*) \| status$", src, re.M).group(1).split(" | ")
    reported = re.findall(r"\*qwen4-([a-z]+)\.sh\*\) mode=\1;;", src)
    assert sorted(accepted) == sorted(usage) == sorted(reported) == sorted(MODES)
    for m in accepted:
        assert os.path.exists(os.path.join(D, f"qwen4-{m}.sh")), m


def test_lite_pressure_run_by_default_locks_the_list_lite_locks(tmp_path):
    # a lock plan belongs to one model file (expert_lock.py refuses another file's), so the default run takes the lock
    # list from the server script it measures instead of naming plans of its own
    src = open(os.path.join(D, "run-qwen4-medium.sh")).read()
    picked = [re.search(rf"^{v}=.*$", src, re.M).group(0) for v in ("B", "LITE", "MODEL")]
    picked += re.findall(r"^LOCKS=.*$", src, re.M)
    default = re.search(r"^\[ \$# -eq 0 \] && set -- .*$", src, re.M).group(0)
    bench = tmp_path / "AI Staging" / "fp-bench"
    bench.mkdir(parents=True)

    def default_lock_lists(lite_src):
        (bench / "qwen4-lite.sh").write_text(lite_src)
        env = {k: v for k, v in os.environ.items() if k != "LITE"}
        env.update(FP_BENCH=str(bench))
        out = subprocess.run(["bash", "-c", "\n".join(picked + [default, 'printf "%s\\n" "$@"'])],
                             capture_output=True, text=True, check=True, env=env).stdout.splitlines()
        assert out, "the default run has configs"
        return {cfg.split("|")[1] for cfg in out} - {"none"}

    lite_pairs = re.search(r"^PAIRS=\$\{QWEN4_LOCK_PAIRS:-(.*)\}$", script("lite"), re.M).group(1)
    assert default_lock_lists(script("lite")) == {lite_pairs}
    other = re.sub(r"^PAIRS=.*$", "PAIRS=${QWEN4_LOCK_PAIRS:-/other-plan.json}", script("lite"), flags=re.M)
    assert default_lock_lists(other) == {"/other-plan.json"}


def test_lite_pressure_run_passes_each_config_field_whole_even_with_spaces():
    # the bench folder has a space ("AI Staging"), so a lock list below it must reach run() as one argument
    src = open(os.path.join(D, "run-qwen4-medium.sh")).read()
    body = [re.search(r"^  IFS='\|' read -r tag pairs where env <<< \"\$cfg\"$", src, re.M).group(0),
            re.search(r"^  run .*\$env.*$", src, re.M).group(0)]
    stub = 'run() { printf "%s\\n" "$#" "$@"; }'
    cfgs = ["lock11|/srv/x/AI Staging/fp-bench/runs/p.json|in|A=1", "lock0|none|in", "t|/a b/p.json|"]
    want = [["4", "lock11", "/srv/x/AI Staging/fp-bench/runs/p.json", "in", "A=1"], ["3", "lock0", "none", "in"],
            ["3", "t", "/a b/p.json", "in"]]
    assert cfgs and len(cfgs) == len(want), "one expected result per config"
    for cfg, expect in zip(cfgs, want):
        out = subprocess.run(["bash", "-c", "\n".join([stub, f"cfg='{cfg}'"] + body)], capture_output=True,
                             text=True, check=True).stdout.splitlines()
        assert out == expect, cfg

"""The speech run scripts (Plan 4 part D) run in the bench folder in AI Staging and quote its path wherever they expand
it: the path has a space, so an unquoted $B (or a variable set from it) would split. The same rule and scanner as
test_llama_install_paths.py's for the llama scripts."""
import importlib.util
import os

D = os.path.join(os.path.dirname(__file__), "..", "research", "speech")
SCRIPTS = ["run-breeze-d3.sh", "run-breeze-quality.sh", "mutate-depth-attn.sh", "run-breeze-kld.sh", "mutate-depth-kld.sh"]
MAC_SCRIPTS = ["mutate-depth-kld-py.sh"]   # run on the Mac from the repo's root: no bench folder

_spec = importlib.util.spec_from_file_location("install_paths", os.path.join(os.path.dirname(__file__),
                                                                             "test_llama_install_paths.py"))
ip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ip)


def lines(name):
    return [l for l in open(os.path.join(D, name)).read().splitlines() if not l.lstrip().startswith("#")]


def test_the_speech_scripts_run_in_the_bench_folder_in_ai_staging():
    assert SCRIPTS
    for name in SCRIPTS:
        code = "\n".join(lines(name))
        assert f'B=${{FP_BENCH:-"{ip.BENCH}"}}' in code, name
        assert 'cd "$B"' in code, name


def test_the_speech_scripts_quote_the_bench_path_wherever_they_expand_it():
    assert SCRIPTS
    for name in SCRIPTS:
        code = "\n".join(lines(name))
        names = ip.bench_vars(code)                      # B and any variable set from it
        assert code.count("$B") >= 1, name                # at least the cd into it
        bad = [code[:i].count("\n") for i in ip.unquoted_b(code, tuple(sorted(names)))]
        assert not bad, (name, [code.splitlines()[k] for k in bad])


def test_the_speech_scripts_parse_with_bash():
    import subprocess
    assert SCRIPTS
    for name in SCRIPTS:
        p = subprocess.run(["bash", "-n", os.path.join(D, name)], capture_output=True, text=True)
        assert p.returncode == 0, (name, p.stderr)


def test_the_mac_side_speech_scripts_parse_with_bash():
    import subprocess
    assert MAC_SCRIPTS
    for name in MAC_SCRIPTS:
        p = subprocess.run(["bash", "-n", os.path.join(D, name)], capture_output=True, text=True)
        assert p.returncode == 0, (name, p.stderr)

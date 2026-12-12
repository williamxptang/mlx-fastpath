"""Where PC-02's llama.cpp and the bench folder live. llama.cpp: since 2026-12-09 in <pc>/EVO/llama.cpp (owner's drive rule: the EVO holds the
apps that run on PC-02's Linux; /opt/llama went to the Trash). Scripts and tools still in use must name the new place;
scripts of finished runs keep the paths they ran with, as the record of what ran. The bench folder (the run scripts,
clients, eval data and raw runs) moved from ~/fp-bench on the system drive to "AI Staging" on the Sabrent
(owner 2026-12-09: "so it should be in AI staging")."""
import os
import re

D = os.path.join(os.path.dirname(__file__), "..", "research", "llama_server")
INSTALL = "<pc>/EVO/llama.cpp/"        # source/ = the checkout with its builds, server/ = the mode scripts
OLD = "/opt/llama"
# in use: what qwen4-server runs (the mode scripts, the switch, the locker), the run and check scripts that start it,
# and the tools whose defaults point into the checkout
LIVE = ["qwen4-fast.sh", "qwen4-lite.sh", "qwen4-mode", "expert_lock.py", "gguf_diff.py", "run-qwen4-medium.sh",
        "run-qwen4-iq4-eval.sh", "check-qwen4-live.sh", "mutate-sleep.sh", "run-qwen4-sleep.sh"]


def test_scripts_in_use_name_the_llama_install_on_the_evo_not_opt_llama():
    assert LIVE, "at least one script in use"
    for name in LIVE:
        src = open(os.path.join(D, name)).read()
        assert OLD not in src, f"{name} still names {OLD}"
        assert INSTALL in src, f"{name} does not name {INSTALL}"


def test_every_install_path_points_into_its_source_or_server_folder():
    for name in LIVE:
        paths = re.findall(re.escape(INSTALL) + r"([^/\s\"']+)", open(os.path.join(D, name)).read())
        assert paths, name
        assert set(paths) <= {"source", "server"}, (name, set(paths))


BENCH = "<pc>/Sabrent/AI Staging/fp-bench"
OLD_BENCH = re.compile(r"~/fp-bench|\$HOME/fp-bench|~/fp-bench")
BENCH_USERS = ["run-qwen4-medium.sh", "run-qwen4-iq4-eval.sh", "check-qwen4-live.sh", "run-qwen4-sleep.sh"]   # the scripts in use run there


def code_lines(name):
    return [l for l in open(os.path.join(D, name)).read().splitlines() if not l.lstrip().startswith("#")]


def unquoted_b(line, names=("B",)):
    """positions of $B (or another of names) outside double quotes in a script's text (bash would split the path at
    its space there). Limit: a double quote nested in $(...) inside a quoted string flips the state, so a $B inside
    such a substitution is not judged; the scripts use $B in no $(...)."""
    var = re.compile(r"\$(%s)\b|\$\{(%s)\}" % ("|".join(names), "|".join(names)))
    out, dq, i = [], False, 0
    while i < len(line):
        c = line[i]
        if c == "\\":
            i += 2
            continue
        if c == '"':
            dq = not dq
        elif c == "'" and not dq:
            i = line.find("'", i + 1) + 1 or len(line)
            continue
        elif c == "#" and not dq and (i == 0 or line[i - 1] in " \t\n"):    # a comment, to the end of its line
            i = line.find("\n", i)
            i = len(line) if i < 0 else i
            continue
        elif not dq and var.match(line, i):
            out.append(i)
        i += 1
    return out


def test_scripts_in_use_run_in_the_bench_folder_in_ai_staging():
    assert BENCH_USERS and set(BENCH_USERS) <= set(LIVE)
    for name in BENCH_USERS:
        code = "\n".join(code_lines(name))
        assert f'B=${{FP_BENCH:-"{BENCH}"}}' in code, name
        assert 'cd "$B"' in code, name
        assert not [l for l in code_lines(name) if OLD_BENCH.search(l)], name


def bench_vars(code):
    """B and every variable a script sets from it (they hold the spaced path too)"""
    names = {"B"}
    while True:
        # NAME=$B/.., NAME="$B/..", NAME=${NAME:-"$B/.."}: a value that starts with the path (not one read from it)
        more = set(re.findall(r'^\s*(\w+)=(?:\$\{\w+:-)?"?\$\{?(?:%s)\b' % "|".join(sorted(names)), code, re.M)) - names
        if not more:
            return names
        names |= more


def test_the_bench_path_is_quoted_wherever_the_scripts_in_use_expand_it():
    # the bench path has a space: an unquoted $B (or a variable set from it) splits it, and systemd splits
    # ReadWritePaths= at spaces even when the shell passes it whole, so that value needs its own inner quotes
    assert unquoted_b('cd $B') and unquoted_b('x "$B" $B/y') == [7] and not unquoted_b('-p "W=\\"$B/r\\""') and not unquoted_b('a  # $B')
    assert bench_vars('B=x\nL=${L:-"$B/l"}\nM=$L/m\nN=$O\nR=$(cat "$L")') == {"B", "L", "M"} and unquoted_b('f $L', ("B", "L"))
    bench_setters = [n for n in LIVE if any(l.lstrip().startswith("B=") for l in code_lines(n))]
    assert set(BENCH_USERS) <= set(bench_setters)
    for name in bench_setters:
        code = "\n".join(code_lines(name))                         # whole: quoted strings can span lines
        uses = [l for l in code_lines(name) if "$B" in l or "${B}" in l]
        assert uses, name                                            # at least the cd into it
        names = bench_vars(code)
        bad = [code[:i].count("\n") for i in unquoted_b(code, tuple(sorted(names)))]
        assert not bad, (name, [code.splitlines()[k] for k in bad])
    props = [(n, p) for n in BENCH_USERS for l in code_lines(n) for p in re.findall(r"ReadWritePaths=(\S*\$B\S*)", l)]
    assert props, "a sandboxed unit writes below the bench path"
    for name, prop in props:
        assert prop.startswith('\\"'), (name, prop)

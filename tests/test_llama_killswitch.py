"""The slot and medium/lite run scripts on PC-02 run each config under a kill switch (a watcher that stops the server
and writes a kill file). A config that ends because the kill switch fired must end the whole run (its run() returns 2),
however far it got; a server that died on its own ends only that config (returns 1). The scripts' own run() is run
here with the server, the clients and the watcher stood in for."""
import os
import re
import subprocess

import pytest

D = os.path.join(os.path.dirname(__file__), "..", "research", "llama_server")

# Stand-ins: the server starts, every client call succeeds, the server is found dead in the busy 60k probe.
# DEATH is "kill" (the kill switch stopped it: kill file written) or "own" (it died by itself: no kill file).
STANDINS = r'''
log() { :; }; gio() { :; }; python3() { :; }; tee() { cat >/dev/null; }; journalctl() { :; }
killswitch() { exec >/dev/null 2>&1; sleep 20; }   # the watcher; off the test's output pipes
serve() { return 0; }
phase() { :; }; hog() { :; }; rm_kill() { :; }; swap_used() { echo 0; }; diag_on() { :; }; diag_off() { :; }
died() { [ "$DEATH" = kill ] && echo "swap grew" > $KILL; return 1; }
alive() { died; }                  # run-qwen4-medium.sh: the health check after the busy probe
probe() { died; }                  # run-qwen4-slots.sh: the busy probe itself
'''


def run_function(script):
    src = open(os.path.join(D, script)).read()
    return re.search(r"^run\(\) \{.*?^\}$", src, re.M | re.S).group(0)


@pytest.mark.parametrize("script, args", [
    ("run-qwen4-medium.sh", "lock11 none in"),
    ("run-qwen4-slots.sh", "lite-4 qwen4-lite.sh 4 2024 kvu"),
])
@pytest.mark.parametrize("death, code", [("kill", 2), ("own", 1)])
def test_a_server_lost_in_the_busy_probe_ends_the_run_only_when_the_kill_switch_fired(tmp_path, script, args,
                                                                                      death, code):
    body = f"""set -u
KILL={tmp_path}/killed; R={tmp_path}/r; C={tmp_path}/c; P={tmp_path}/p; Q={tmp_path}/q; W={tmp_path}/w
N=t; U=http://127.0.0.1:1; DEATH={death}
{STANDINS}
{run_function(script)}
run {args}
"""
    r = subprocess.run(["bash", "-c", body], capture_output=True, text=True, timeout=60)
    assert r.returncode == code, r.stderr

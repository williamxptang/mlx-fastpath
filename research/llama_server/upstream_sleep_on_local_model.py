# Runs upstream's unit/test_sleep.py (full sleep mode) against a local model instead of its Hugging Face preset.
# Copy into llama.cpp's tools/server/tests/ and run from there with --noconftest, LLAMA_TEST_HYBRID_GGUF and LLAMA_SERVER_BIN_PATH set.
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.getcwd(), "unit"))
import utils

_preset = utils.ServerPreset.tinyllama2


def _local():
    server = _preset()
    server.offline = False
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = os.environ["LLAMA_TEST_HYBRID_GGUF"]
    return server


utils.ServerPreset.tinyllama2 = staticmethod(_local)
os.environ.setdefault("PORT", "8095")

from test_sleep import *  # noqa: E402,F401,F403


@pytest.fixture(autouse=True)
def stop_servers():
    # conftest.py's fixture: the servers stop after each test (this file runs with --noconftest)
    yield
    for s in set(utils.server_instances):
        s.stop()

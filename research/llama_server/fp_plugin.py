# conftest.py without its session fixture that downloads every preset model: port and stop-after-each-test only.
import os
import pytest
os.environ.setdefault("PORT", "8090")
from utils import server_instances


@pytest.fixture(autouse=True)
def stop_server_after_each_test():
    yield
    for server in set(server_instances):
        server.stop()

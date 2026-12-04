import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Tests use a temp copy of the data and a frozen clock. Set BEFORE the MCP server starts.
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="hostel-test-")
os.environ["HOSTEL_NOW"] = "2026-12-01T08:30"
os.environ["TRACE_DIR"] = os.path.join(os.environ["DATA_DIR"], "traces")

import pytest  # noqa: E402

from core.context import GuestContext  # noqa: E402
from mcp_server import store  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_data():
    store.reset()
    yield


@pytest.fixture(scope="session")
def conn():
    from core.mcp_client import MCPConnection
    c = MCPConnection()
    yield c
    c.close()


@pytest.fixture
def guest():
    return GuestContext(guest_id="G001", room="305", name="Aisha Khan")

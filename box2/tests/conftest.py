"""Shared helpers for the shipped Box 2 test.

Two things live here. The box2 directory path (BOX2_DIR), and the hermetic
selection guard: `-m "not integration and not slow"` is the selection that runs
without live services. While that selection is active, a socket to a fleet
service port on this host, or to another box's pinned address, is refused with
HermeticViolation - a test that needs a running service fails and says it must
carry the `integration` marker, instead of reaching the live service. A test
that asks for a live fixture is marked `integration` at collection, so no
module can forget it. BOX2_HERMETIC_GUARD=0 turns the guard off (for debugging
the guard itself, never for a run whose result is reported).
"""
import os
import socket
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BOX2_DIR = REPO_ROOT / "box2"

# This box's service ports: the LAN contract, then the loopback-only ports that must
# never be reachable off-box.
LAN_PORTS = (4000, 8080, 6333, 8200)
LOCAL_ONLY_PORTS = (8100, 8300, 8400, 8642, 8650)
GUARDED_PORTS = frozenset(LAN_PORTS + LOCAL_ONLY_PORTS
                          + (6334, 5432, 2375, 8000, 8001, 8002, 8003, 8004, 8188, 8189, 445,
                             8090))  # 8090: the second-model client port
# Every box name resolves in the fleet; the IP is the fallback for the day a
# hosts file goes missing.
FLEET = {
    "box1": "192.0.2.206",
    "box2": "192.0.2.117",
    "box3": "192.0.2.133",
    "box4": "192.0.2.101",
}
FLEET_ADDRESSES = frozenset(set(FLEET) | set(FLEET.values()))
LOOPBACK_NAMES = frozenset({"localhost", "::1", "0.0.0.0"})

LIVE_FIXTURES = frozenset({
    "requires_gateway", "requires_qdrant", "requires_encoders", "requires_memory_engine",
    "requires_extraction", "requires_webui", "webui_admin_token", "backup_verified",
})


class HermeticViolation(ConnectionRefusedError):
    """A hermetic-selection test tried to reach a live service."""


def hermetic_selection(config) -> bool:
    expr = " ".join(str(config.getoption("markexpr", "") or "").split())
    return "not integration" in expr


def guarded_address(address) -> bool:
    try:
        host, port = str(address[0]).lower(), int(address[1])
    except (TypeError, ValueError, IndexError):
        return False
    if host in FLEET_ADDRESSES:
        return True
    if host in LOOPBACK_NAMES or host.startswith("127."):
        return port in GUARDED_PORTS
    return False


def install_hermetic_guard():
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    if getattr(original_connect, "_box2_hermetic_guard", False):
        return

    def connect(self, address):
        if guarded_address(address):
            raise HermeticViolation(
                "hermetic selection: this test tried to reach the live service at %r. A test"
                " that needs a running service is `integration` - mark it (box2/tests/conftest.py,"
                " 'the hermetic selection')." % (address,))
        return original_connect(self, address)

    def connect_ex(self, address):
        if guarded_address(address):
            return 10061 if os.name == "nt" else 111     # connection refused
        return original_connect_ex(self, address)

    connect._box2_hermetic_guard = True
    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex


def pytest_configure(config):
    if hermetic_selection(config) and os.environ.get("BOX2_HERMETIC_GUARD", "1") != "0":
        install_hermetic_guard()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    for item in items:
        if LIVE_FIXTURES & set(getattr(item, "fixturenames", ()) or ()):
            item.add_marker(pytest.mark.integration)

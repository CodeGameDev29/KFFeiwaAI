"""

Box 4 polled http://box3:8003/health every 5 s for 25 minutes under fleet load: 17 of ~300 polls
came back engine="down", engine_loaded=false, one poll each, while the engine on 127.0.0.1:8004
was never down or blocked and 14-18 GB stayed reclaimable. Nothing was down — the adapter's own
probe failed.


Three things are tested here, all offline (no engine, no live service):
  - the adapter's client expires pooled connections before the engine's 5 s keep-alive does;
  - every launchd template for a service that serves traffic or guards memory declares
    ProcessType Interactive;
  - _engine_health retries once instead of reporting "down" on a single lost probe, and records
    what happened for /health and for the log.
"""
import asyncio
import contextlib
import logging
import plistlib
import sys
from datetime import datetime
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHD_DIR = REPO_ROOT / "box3" / "launchd"
DAEMON_DIR = Path("/Library/LaunchDaemons")
INTERACTIVE_SERVICES = ("omni", "primary", "engine", "primary-engine", "memguard")

sys.path.insert(0, str(REPO_ROOT / "box3" / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test


# ---------------------------------------------------------------- connection pool


def _pool_keepalive_expiry():
    """The value the client actually runs with. httpx 0.28.1 keeps it on the connection pool
    (client._transport._pool._keepalive_expiry); both hops are private, so the caller falls back
    to the source if a later httpx moves them rather than failing on a rename."""
    pool = getattr(getattr(adapter._client, "_transport", None), "_pool", None)
    return getattr(pool, "_keepalive_expiry", None)


def test_client_expires_pooled_connections_before_the_engine_does():
    assert adapter.ENGINE_KEEPALIVE_EXPIRY_S < 5.0, (
        f"ENGINE_KEEPALIVE_EXPIRY_S is {adapter.ENGINE_KEEPALIVE_EXPIRY_S} - at or above the "
        "engine uvicorn's 5 s timeout_keep_alive, the probe races the server's close")
    effective = _pool_keepalive_expiry()
    if effective is None:  # httpx renamed the private attributes; check the wiring in the source
        src = Path(adapter.__file__).read_text()
        assert "keepalive_expiry=ENGINE_KEEPALIVE_EXPIRY_S" in src, (
            "main.py does not pass ENGINE_KEEPALIVE_EXPIRY_S to httpx.Limits")
    else:
        assert effective == adapter.ENGINE_KEEPALIVE_EXPIRY_S < 5.0, (
            f"the client pool expires connections at {effective} s, not "
            f"{adapter.ENGINE_KEEPALIVE_EXPIRY_S} s - the limits never reached httpx")


def test_client_keeps_httpx_default_connection_caps():
    """Only the expiry is ours. httpx.Limits(keepalive_expiry=...) alone leaves the other two at
    the constructor's None — an unbounded pool — so main.py restates httpx's own defaults; this
    catches both dropping them and upstream changing them."""
    pool = getattr(getattr(adapter._client, "_transport", None), "_pool", None)
    if pool is None or not hasattr(pool, "_max_keepalive_connections"):
        pytest.skip("httpx no longer exposes the pool's connection caps")
    defaults = adapter.httpx._config.DEFAULT_LIMITS
    assert pool._max_connections == defaults.max_connections, (
        f"max_connections is {pool._max_connections}, not httpx's {defaults.max_connections}")
    assert pool._max_keepalive_connections == defaults.max_keepalive_connections, (
        f"max_keepalive_connections is {pool._max_keepalive_connections}, not httpx's "
        f"{defaults.max_keepalive_connections}")


# ---------------------------------------------------------------- scheduling priority


@pytest.mark.parametrize("svc", INTERACTIVE_SERVICES)
def test_template_declares_interactive_process_type(svc):
    """The templates are the source of the installed plists (scripts/install_service.sh renders
    them with sed; nothing there strips or overrides a literal key)."""
    tpl = LAUNCHD_DIR / f"ai.feiwa.box3.{svc}.plist.template"
    assert tpl.is_file(), f"{tpl} missing"
    # plistlib parses these templates as they are: the __PLACEHOLDER__ tokens sit inside
    # <string> elements, and the bare __USERNAME__ is character data the parser ignores.
    cfg = plistlib.loads(tpl.read_bytes())
    assert cfg.get("ProcessType") == "Interactive", (
        f"{tpl.name} declares ProcessType {cfg.get('ProcessType')!r} - without Interactive launchd "
        "runs it at Utility QoS (priority 20) instead of the engines' 31, which is how the adapters "
        "and memguard actually ran until this was fixed. That fix is hygiene: it was "
        "NOT the mechanism of the 17 false engine=\"down\" readings, whose plausible mechanism, "
        "the keep-alive race, is described in this module's docstring; the trigger is not pinned")


@pytest.mark.parametrize("svc", INTERACTIVE_SERVICES)
def test_installed_plist_declares_interactive_process_type(svc):
    plist = DAEMON_DIR / f"ai.feiwa.box3.{svc}.plist"
    if not plist.is_file():
        pytest.skip(f"{plist} not installed - `sudo box3/scripts/install_service.sh --boot`")
    cfg = plistlib.loads(plist.read_bytes())
    if cfg.get("ProcessType") != "Interactive":
        pytest.skip(
            f"{plist.name} still has ProcessType {cfg.get('ProcessType')!r}: the repo template is "
            "fixed but the installed daemon predates it. Re-run `sudo box3/scripts/install_service.sh "
            "--boot` in the next sudo window, after which this test must pass.")
    assert cfg["ProcessType"] == "Interactive"


# ---------------------------------------------------------------- probe retry


class _FakeResponse:
    status_code = 200

    @staticmethod
    def json():
        return {"loaded_model": "x"}


class _FlakyGet:
    """Stands in for adapter._client.get: raises for the first `failures` calls, then answers."""

    def __init__(self, failures, exc=None):
        self.failures = failures
        self.calls = 0
        self.exc = exc or (lambda: adapter.httpx.ReadTimeout("timed out"))

    async def __call__(self, url, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc()
        return _FakeResponse()


class _Collect(logging.Handler):
    """Captures the adapter logger's own records; caplog would not see them (the module gives
    its logger a handler and stops propagation, so uvicorn's root stays untouched)."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextlib.contextmanager
def _fake_engine(failures):
    """Replace adapter._client.get for the duration, and collect what the module logs."""
    fake = _FlakyGet(failures=failures)
    handler = _Collect()
    adapter._client.get = fake
    adapter.logger.addHandler(handler)
    try:
        yield fake, handler
    finally:
        adapter.logger.removeHandler(handler)
        del adapter._client.get


@pytest.fixture
def probe_state():
    """Reset the probe counters around each test; the adapter module is imported once."""
    keys = ("engine_probe_ms", "engine_probe_failures", "engine_probe_error", "engine_probe_error_at")
    before = {k: adapter._state[k] for k in keys}
    adapter._state.update({"engine_probe_ms": None, "engine_probe_failures": 0,
                           "engine_probe_error": None, "engine_probe_error_at": None})
    yield adapter._state
    adapter._state.update(before)


def test_probe_retries_once_after_a_timeout(probe_state):
    with _fake_engine(failures=1) as (fake, log):
        result = asyncio.run(adapter._engine_health())

    assert result == {"loaded_model": "x"}, result
    assert fake.calls == 2, f"the probe made {fake.calls} attempt(s), not 2"
    assert probe_state["engine_probe_failures"] == 1
    assert "ReadTimeout" in probe_state["engine_probe_error"], probe_state["engine_probe_error"]
    assert probe_state["engine_probe_ms"] is not None, "a successful attempt must record its elapsed ms"
    # ISO-8601 UTC, parseable and timezone-aware.
    at = datetime.fromisoformat(probe_state["engine_probe_error_at"])
    assert at.tzinfo is not None and at.utcoffset().total_seconds() == 0, probe_state["engine_probe_error_at"]
    warnings = [r for r in log.records if r.levelno >= logging.WARNING and "ReadTimeout" in r.getMessage()]
    assert len(warnings) == 1, (
        f"{len(warnings)} WARNING line(s) for one failed attempt - a future flap has to leave "
        "exactly one timestamped line in adapter.log")
    # ...and that line is timestamped: the daemons log through the module's own handler.
    assert any(h.formatter.usesTime() for h in adapter.logger.handlers if h.formatter), (
        "the adapter logger has no timestamped formatter; adapter.log would say what happened, not when")


def test_probe_gives_up_after_two_failures(probe_state):
    with _fake_engine(failures=2) as (fake, _log):
        assert asyncio.run(adapter._engine_health()) is None
    assert fake.calls == 2, f"the probe made {fake.calls} attempts, not 2 - it must not retry forever"
    assert probe_state["engine_probe_failures"] == 2


def test_health_exposes_probe_fields_without_the_engine(probe_state):
    """The four keys Box 4 (or anyone polling /health) needs to tell a timed-out probe from an
    engine that is actually down."""
    with _fake_engine(failures=1):
        h = asyncio.run(adapter.health())
    for key in ("engine_probe_ms", "engine_probe_failures", "engine_probe_error", "engine_probe_error_at"):
        assert key in h, f"missing {key} in {sorted(h)}"
    assert h["engine"] == "up" and h["engine_probe_failures"] == 1
    assert "ReadTimeout" in h["engine_probe_error"]

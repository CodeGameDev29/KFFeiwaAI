"""

Why it exists: Box 1 swaps `primary` to Qwen3.8 and this box's replica on :8003 follows later. The
Qwen3.8 chat template (lines 46-50) raise_exception's on any reasoning_effort outside
('xhigh', 'medium', 'low') while thinking is on, and mlx-vlm 0.6.17 hands the request's value to
the template untouched (server/request_normalization.py:42-75, server/generation.py:815-823), so
Box 2's `minimal` (trivial turns, memory directives) and `high` (research turns) would be engine
500s on the replica. The adapter maps them - ONLY for a template that enforces a set. On Qwen3.6
and on omni's Nemotron template the body must stay exactly what it was.

Every row drives `box3/adapter/main.py` in-process with the engine replaced, like
test_18_adapter_fixes.py, so it proves the code WITHOUT the live adapter, which keeps running the
version it was last kickstarted on. The map goes live at the next kickstart of the adapter.

The 3.8 template is the vendor file itself (mlx-community/Qwen3.8-27B-4bit revision
10c35caafbb80f7dc6a7a432cdd11af10a6d4818, sha256 pinned below), committed as a fixture and copied
into each test's own model directory. The 3.6 and omni rows read the installed templates and skip
where a model is not installed.
"""
import asyncio
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

from conftest import BOX3_HOME, MODEL_DIR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test

QWEN38_TEMPLATE = Path(__file__).resolve().parent / "fixtures" / "qwen3.8-27b.chat_template.jinja"
QWEN38_TEMPLATE_SHA256 = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
QWEN36_DIR = BOX3_HOME / "models" / "Qwen3.6-27B-4bit"
QWEN38_SET = ("xhigh", "medium", "low")


class _Req:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


@pytest.fixture(autouse=True)
def isolate_adapter_state(monkeypatch):
    """`main` is imported once per session: hand its state back, and start every row with the
    template cache empty, the valve unset and thinking on by default (the replica's plist sets
    OMNI_DEFAULT_THINKING=1)."""
    state, jobs = dict(adapter._state), dict(adapter._jobs)
    monkeypatch.setattr(adapter, "_template_efforts_cache", {})
    monkeypatch.setattr(adapter, "REASONING_EFFORT_DEFAULT", None)
    monkeypatch.setattr(adapter, "REASONING_EFFORT_FORCED", None)
    monkeypatch.setattr(adapter, "DEFAULT_THINKING", True)
    monkeypatch.setitem(adapter._state, "reasoning_effort_forced", 0)
    monkeypatch.setitem(adapter._state, "reasoning_effort_mapped", 0)
    monkeypatch.setitem(adapter._state, "reasoning_effort_dropped", 0)
    yield
    adapter._state.clear(); adapter._state.update(state)
    adapter._jobs.clear(); adapter._jobs.update(jobs)
    if adapter._sem._value != adapter.MAX_INFLIGHT:
        adapter._sem = asyncio.Semaphore(adapter.MAX_INFLIGHT)


@pytest.fixture
def qwen38(tmp_path, monkeypatch):
    """A model directory holding the real Qwen3.8 template, as the engine's model."""
    d = tmp_path / "Qwen3.8-27B-4bit"
    d.mkdir()
    shutil.copyfile(QWEN38_TEMPLATE, d / "chat_template.jinja")
    monkeypatch.setitem(adapter._state, "engine_model", str(d))
    return d


@pytest.fixture
def qwen36(tmp_path, monkeypatch):
    """A model directory holding the installed Qwen3.6 template (it enforces no effort set)."""
    src = QWEN36_DIR / "chat_template.jinja"
    if not src.exists():
        pytest.skip(f"Qwen3.6 replica model not installed at {QWEN36_DIR}")
    d = tmp_path / "Qwen3.6-27B-4bit"
    d.mkdir()
    shutil.copyfile(src, d / "chat_template.jinja")
    monkeypatch.setitem(adapter._state, "engine_model", str(d))
    return d


def _body(**extra):
    return {"model": adapter.SERVED_NAME, "max_tokens": 8,
            "messages": [{"role": "user", "content": "hello"}], **extra}


def _normalize(body):
    return asyncio.run(adapter._normalize_body(body, []))


def _counters():
    return adapter._state["reasoning_effort_mapped"], adapter._state["reasoning_effort_dropped"]


# ---------------------------------------------------------------- the parser


def test_fixture_is_the_vendor_qwen38_template():
    assert hashlib.sha256(QWEN38_TEMPLATE.read_bytes()).hexdigest() == QWEN38_TEMPLATE_SHA256


def test_parser_reads_the_qwen38_set(qwen38):
    assert adapter._template_efforts(str(qwen38)) == QWEN38_SET


def test_parser_finds_no_set_in_the_installed_qwen36_template():
    if not (QWEN36_DIR / "chat_template.jinja").exists():
        pytest.skip(f"Qwen3.6 replica model not installed at {QWEN36_DIR}")
    assert adapter._template_efforts(str(QWEN36_DIR)) is None


def test_parser_finds_no_set_in_the_omni_template():
    """Omni's Nemotron template reads enable_thinking only: the omni body must never be touched."""
    if not (MODEL_DIR / "chat_template.jinja").exists():
        pytest.skip(f"omni model not installed at {MODEL_DIR}")
    assert "resolved_reasoning_effort" not in (MODEL_DIR / "chat_template.jinja").read_text()
    assert adapter._template_efforts(str(MODEL_DIR)) is None


def test_parser_says_not_enforced_when_the_template_cannot_be_read(tmp_path):
    assert adapter._template_efforts(str(tmp_path / "no-such-model")) is None
    assert adapter._template_efforts(None) is None
    (tmp_path / "chat_template.jinja").write_bytes(b"\xff\xfe not utf-8 \xff")
    assert adapter._template_efforts(str(tmp_path)) is None


# ---------------------------------------------------------------- the map, on the 3.8 template


@pytest.mark.parametrize("incoming, sent", [
    ("minimal", "low"),
    ("high", "xhigh"),
    ("max", "xhigh"),
    ("HIGH", "xhigh"),
])
def test_efforts_the_template_would_refuse_are_mapped(qwen38, incoming, sent):
    out = _normalize(_body(reasoning_effort=incoming, enable_thinking=True))
    assert out["reasoning_effort"] == sent
    assert out["enable_thinking"] is True and out["chat_template_kwargs"]["enable_thinking"] is True
    assert _counters() == (1, 0)


@pytest.mark.parametrize("effort", QWEN38_SET)
def test_efforts_the_template_accepts_are_unchanged(qwen38, effort):
    out = _normalize(_body(reasoning_effort=effort, enable_thinking=True))
    assert out["reasoning_effort"] == effort
    assert _counters() == (0, 0)


@pytest.mark.parametrize("off", ["none", "off", "None"])
def test_none_turns_thinking_off_in_both_places_and_drops_the_field(qwen38, off):
    """Through the adapter `enable_thinking` is always explicit, so the engine never derives it from
    the effort (request_normalization.py:157-162): `none` has to become thinking-off HERE, in both
    places the adapter mirrors it, or the template sees thinking on with effort `none` and raises."""
    out = _normalize(_body(reasoning_effort=off, enable_thinking=True))
    assert "reasoning_effort" not in out
    assert out["enable_thinking"] is False
    assert out["chat_template_kwargs"]["enable_thinking"] is False
    assert _counters() == (1, 0)


def test_box2_small_call_shape_none_with_thinking_off_in_kwargs(qwen38):
    """Box 2's small calls: reasoning_effort none + chat_template_kwargs {enable_thinking: false}."""
    out = _normalize(_body(reasoning_effort="none", chat_template_kwargs={"enable_thinking": False}))
    assert "reasoning_effort" not in out
    assert out["enable_thinking"] is False and out["chat_template_kwargs"] == {"enable_thinking": False}


def test_an_effort_under_chat_template_kwargs_is_mapped_in_place(qwen38):
    out = _normalize(_body(chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "minimal"}))
    assert out["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in out, "a kwargs-only effort is mapped where the client put it, not lifted"
    assert _counters() == (1, 0)


def test_none_under_chat_template_kwargs_turns_thinking_off_in_both_places(qwen38):
    out = _normalize(_body(enable_thinking=True,
                           chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "none"}))
    assert "reasoning_effort" not in out["chat_template_kwargs"]
    assert out["enable_thinking"] is False and out["chat_template_kwargs"]["enable_thinking"] is False


def test_both_places_are_mapped_independently(qwen38):
    out = _normalize(_body(reasoning_effort="high",
                           chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "minimal"}))
    assert out["reasoning_effort"] == "xhigh" and out["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert _counters() == (2, 0)


@pytest.mark.parametrize("unknown", ["turbo", "ultra", 7])
def test_an_unknown_effort_is_dropped_and_counted(qwen38, unknown):
    out = _normalize(_body(reasoning_effort=unknown, enable_thinking=True))
    assert "reasoning_effort" not in out
    assert out["enable_thinking"] is True, "an unknown effort must not change the thinking mode"
    assert _counters() == (0, 1)


@pytest.mark.parametrize("thinking", [True, False])
def test_absent_stays_absent(qwen38, thinking):
    out = _normalize(_body(enable_thinking=thinking))
    assert "reasoning_effort" not in out and "reasoning_effort" not in out["chat_template_kwargs"]
    assert _counters() == (0, 0)


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_a_blank_effort_is_left_as_the_engine_reads_it(qwen38, blank):
    """mlx-vlm reads None and blank strings as no effort (request_normalization.py:43-47)."""
    out = _normalize(_body(reasoning_effort=blank, enable_thinking=True))
    assert out["reasoning_effort"] == blank
    assert _counters() == (0, 0)


def test_the_callers_body_is_not_mutated(qwen38):
    ctk = {"enable_thinking": True, "reasoning_effort": "minimal"}
    reasoning = {"effort": "high"}
    body = _body(reasoning_effort="max", chat_template_kwargs=ctk, reasoning=reasoning)
    before = json.dumps(body, sort_keys=True)
    _normalize(body)
    assert json.dumps(body, sort_keys=True) == before


# `reasoning` (string or {effort}) wins over `reasoning_effort` in mlx-vlm
# (request_normalization.py:55-66), so it is fitted the same way or it would bypass the map.

def test_a_reasoning_string_is_mapped(qwen38):
    out = _normalize(_body(reasoning="high", enable_thinking=True))
    assert out["reasoning"] == "xhigh"


def test_a_reasoning_object_effort_is_mapped_and_its_other_keys_kept(qwen38):
    out = _normalize(_body(reasoning={"effort": "minimal", "summary": "auto"}, enable_thinking=True))
    assert out["reasoning"] == {"effort": "low", "summary": "auto"}


def test_a_reasoning_object_with_effort_none_goes_and_thinking_goes_off(qwen38):
    out = _normalize(_body(reasoning={"effort": "none"}, enable_thinking=True))
    assert "reasoning" not in out
    assert out["enable_thinking"] is False and out["chat_template_kwargs"]["enable_thinking"] is False


def test_a_boolean_reasoning_is_left_alone(qwen38):
    out = _normalize(_body(reasoning=True, enable_thinking=True))
    assert out["reasoning"] is True and _counters() == (0, 0)


# ---------------------------------------------------------------- the default valve


def test_the_valve_fills_an_absent_effort_on_a_thinking_turn(qwen38, monkeypatch):
    monkeypatch.setattr(adapter, "REASONING_EFFORT_DEFAULT", "medium")
    out = _normalize(_body(enable_thinking=True))
    assert out["reasoning_effort"] == "medium"


def test_the_valve_leaves_a_thinking_off_turn_alone(qwen38, monkeypatch):
    monkeypatch.setattr(adapter, "REASONING_EFFORT_DEFAULT", "medium")
    out = _normalize(_body(chat_template_kwargs={"enable_thinking": False}))
    assert "reasoning_effort" not in out


def test_the_valve_never_overrides_a_client_effort(qwen38, monkeypatch):
    monkeypatch.setattr(adapter, "REASONING_EFFORT_DEFAULT", "medium")
    assert _normalize(_body(reasoning_effort="low", enable_thinking=True))["reasoning_effort"] == "low"
    kw = _normalize(_body(chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "xhigh"}))
    assert "reasoning_effort" not in kw, "an effort anywhere in the request means it is not absent"
    none = _normalize(_body(reasoning_effort="none", enable_thinking=True))
    assert "reasoning_effort" not in none and none["enable_thinking"] is False


def test_a_valve_the_template_does_not_accept_is_ignored(qwen38, monkeypatch):
    monkeypatch.setattr(adapter, "REASONING_EFFORT_DEFAULT", "high")
    out = _normalize(_body(enable_thinking=True))
    assert "reasoning_effort" not in out


# ---------------------------------------------------------------- a non-enforcing template


PASS_THROUGH_BODIES = [
    _body(reasoning_effort="minimal"),
    _body(reasoning_effort="high", enable_thinking=True),
    _body(reasoning_effort="none", chat_template_kwargs={"enable_thinking": False}),
    _body(reasoning_effort="turbo", chat_template_kwargs={"reasoning_effort": "max", "x": 1}),
    _body(reasoning={"effort": "minimal"}, enable_thinking=False),
    _body(),
]


@pytest.mark.parametrize("body", PASS_THROUGH_BODIES)
def test_a_non_enforcing_template_leaves_the_body_as_it_was(qwen36, body):
    """Byte for byte what _normalize_body produced before the map existed: the model path, the
    enable_thinking mirror, nothing else - whatever effort the client sent."""
    ctk = dict(body.get("chat_template_kwargs") or {})
    ctk.setdefault("enable_thinking", body["enable_thinking"] if isinstance(body.get("enable_thinking"), bool)
                   else adapter.DEFAULT_THINKING)
    expected = {**body, "model": str(qwen36), "chat_template_kwargs": ctk,
                "enable_thinking": bool(ctk["enable_thinking"]),
                "temperature": 0.3, "repetition_penalty": 1.05, "repetition_context_size": 256}
    out = _normalize(body)
    assert json.dumps(out, sort_keys=True) == json.dumps(expected, sort_keys=True)
    assert _counters() == (0, 0)


def test_a_non_enforcing_template_ignores_the_valve(qwen36, monkeypatch):
    monkeypatch.setattr(adapter, "REASONING_EFFORT_DEFAULT", "medium")
    assert "reasoning_effort" not in _normalize(_body(enable_thinking=True))


# ---------------------------------------------------------------- /health


def _health(monkeypatch, loaded):
    async def probe():
        return {"loaded_model": loaded}
    monkeypatch.setattr(adapter, "_engine_health", probe)
    return asyncio.run(adapter.health())


def test_health_reports_the_enforced_set_and_the_counters(qwen38, monkeypatch):
    _normalize(_body(reasoning_effort="minimal", enable_thinking=True))
    _normalize(_body(reasoning_effort="turbo", enable_thinking=True))
    assert _health(monkeypatch, str(qwen38))["reasoning_effort"] == {
        "enforced": list(QWEN38_SET), "default": None, "forced": None, "forced_turns": 0, "mapped": 1, "dropped": 1}


def test_health_reports_a_legal_valve(qwen38, monkeypatch):
    monkeypatch.setattr(adapter, "REASONING_EFFORT_DEFAULT", "low")
    assert _health(monkeypatch, None)["reasoning_effort"]["default"] == "low"
    monkeypatch.setattr(adapter, "REASONING_EFFORT_DEFAULT", "high")
    assert _health(monkeypatch, None)["reasoning_effort"]["default"] is None


def test_health_on_a_non_enforcing_template(qwen36, monkeypatch):
    assert _health(monkeypatch, str(qwen36))["reasoning_effort"] == {
        "enforced": None, "default": None, "forced": None, "forced_turns": 0, "mapped": 0, "dropped": 0}


def test_without_the_env_path_the_engines_loaded_model_is_read(qwen38, monkeypatch):
    """OMNI_ENGINE_MODEL unset: /health and the first request fall back to the engine's
    /health `loaded_model`, and the map still applies."""
    monkeypatch.setitem(adapter._state, "engine_model", None)
    assert _health(monkeypatch, str(qwen38))["reasoning_effort"]["enforced"] == list(QWEN38_SET)
    out = _normalize(_body(reasoning_effort="high", enable_thinking=True))
    assert out["model"] == str(qwen38) and out["reasoning_effort"] == "xhigh"


# ---------------------------------------------------------------- every path to the engine


def _engine_reply():
    return {"id": "x", "created": 1, "model": "m", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ready"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


def test_the_non_streaming_path_sends_the_mapped_effort(qwen38, monkeypatch):
    sent = []

    async def post(engine_body):
        sent.append(engine_body)
        return 200, _engine_reply()

    monkeypatch.setattr(adapter, "_post_engine", post)
    out = asyncio.run(adapter.chat_completions(_Req(_body(reasoning_effort="minimal", enable_thinking=True))))
    assert out.status_code == 200
    assert sent[0]["reasoning_effort"] == "low"


def test_the_streaming_path_sends_the_mapped_effort(qwen38, monkeypatch):
    sent = []

    class _Stream:
        status_code = 200

        async def aiter_lines(self):
            yield 'data: {"choices": [{"index": 0, "delta": {"content": "ready"}}]}'
            yield "data: [DONE]"

        async def aclose(self):
            pass

    async def send(req, **kw):
        sent.append(json.loads(req.content))
        return _Stream()

    monkeypatch.setattr(adapter._client, "send", send)

    async def run():
        resp = await adapter.chat_completions(_Req(_body(reasoning_effort="high", enable_thinking=True,
                                                         stream=True)))
        return [chunk async for chunk in resp.body_iterator]

    frames = asyncio.run(run())
    assert sent[0]["reasoning_effort"] == "xhigh"
    assert any("ready" in (f if isinstance(f, str) else f.decode()) for f in frames)


def test_the_job_path_sends_the_mapped_effort(qwen38, monkeypatch):
    sent = []

    async def post(engine_body):
        sent.append(engine_body)
        return 200, _engine_reply()

    monkeypatch.setattr(adapter, "_post_engine", post)
    jid = "job-effort"
    adapter._jobs[jid] = {"id": jid, "status": "queued", "created": time.time(), "result": None, "error": None}
    asyncio.run(adapter._run_job(jid, _body(reasoning_effort="max", enable_thinking=True)))
    assert adapter._jobs[jid]["status"] == "done", adapter._jobs[jid]["error"]
    assert sent[0]["reasoning_effort"] == "xhigh"



XHIGH_CALLER_SHAPES = {
    "absent": {},
    "minimal+thinking-off": {"reasoning_effort": "minimal", "enable_thinking": False},
    "none": {"reasoning_effort": "none"},
    "low": {"reasoning_effort": "low"},
    "medium-in-kwargs-thinking-off": {"chat_template_kwargs": {"reasoning_effort": "medium", "enable_thinking": False}},
    "high": {"reasoning_effort": "high"},
    "max": {"reasoning_effort": "max"},
    "xhigh": {"reasoning_effort": "xhigh"},
    "unknown": {"reasoning_effort": "turbo"},
    "reasoning-false": {"reasoning": False},
    "reasoning-object-low": {"reasoning": {"effort": "low", "summary": "auto"}},
    "thinking-budget": {"thinking_budget": 64, "enable_thinking": True},
    "anthropic-thinking-disabled": {"thinking": {"type": "disabled"}},
}


@pytest.mark.parametrize("shape", list(XHIGH_CALLER_SHAPES), ids=list(XHIGH_CALLER_SHAPES))
def test_xhigh_every_caller_shape_thinks_at_xhigh(qwen38, monkeypatch, shape):
    monkeypatch.setattr(adapter, "REASONING_EFFORT_FORCED", "xhigh")
    out = _normalize(_body(**XHIGH_CALLER_SHAPES[shape]))
    assert out["enable_thinking"] is True and out["chat_template_kwargs"]["enable_thinking"] is True
    assert out["reasoning_effort"] == "xhigh" and out["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    for key in adapter.THINKING_OVERRIDE_FIELDS:
        assert key not in out and key not in out["chat_template_kwargs"], key
    assert adapter._state["reasoning_effort_forced"] == 1


def test_xhigh_the_forced_value_renders_the_xhigh_instruction(qwen38, monkeypatch):
    """The exact text the model sees: the vendor template's xhigh instruction, thinking open."""
    jinja2 = pytest.importorskip("jinja2")
    monkeypatch.setattr(adapter, "REASONING_EFFORT_FORCED", "xhigh")
    out = _normalize(_body(reasoning_effort="minimal", enable_thinking=False))
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    text = env.from_string(QWEN38_TEMPLATE.read_text()).render(
        messages=out["messages"], add_generation_prompt=True,
        enable_thinking=out["enable_thinking"], reasoning_effort=out["reasoning_effort"])
    assert "Reasoning effort is set to xhigh." in text
    assert not text.rstrip().endswith("</think>"), "thinking must be left open for the model"


def test_xhigh_a_template_without_xhigh_is_not_forced(qwen36, monkeypatch):
    """omni's Nemotron and Qwen3.6 enforce no effort set: the knob never touches their bodies."""
    monkeypatch.setattr(adapter, "REASONING_EFFORT_FORCED", "xhigh")
    out = _normalize(_body(reasoning_effort="minimal", enable_thinking=False))
    assert out["reasoning_effort"] == "minimal" and out["enable_thinking"] is False
    assert adapter._state["reasoning_effort_forced"] == 0


def test_xhigh_health_reports_the_forced_effort(qwen38, monkeypatch):
    monkeypatch.setattr(adapter, "REASONING_EFFORT_FORCED", "xhigh")
    _normalize(_body(reasoning_effort="none"))
    r = _health(monkeypatch, str(qwen38))["reasoning_effort"]
    assert r["forced"] == "xhigh" and r["forced_turns"] == 1


def test_xhigh_the_replica_daemon_template_sets_the_knob():
    import plistlib
    tmpl = Path(__file__).resolve().parents[1] / "launchd" / "ai.feiwa.box3.primary.plist.template"
    assert "<key>OMNI_FORCE_REASONING_EFFORT</key><string>xhigh</string>" in tmpl.read_text()
    omni = Path(__file__).resolve().parents[1] / "launchd" / "ai.feiwa.box3.omni.plist.template"
    assert "OMNI_FORCE_REASONING_EFFORT" not in omni.read_text(), "omni is never forced (the effort override is 27B only)"
    installed = Path("/Library/LaunchDaemons/ai.feiwa.box3.primary.plist")
    if installed.exists():
        env = plistlib.loads(installed.read_bytes())["EnvironmentVariables"]
        assert env.get("OMNI_FORCE_REASONING_EFFORT") == "xhigh", "the installed :8003 daemon is not forced to xhigh"

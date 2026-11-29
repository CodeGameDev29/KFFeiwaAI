"""


Every row drives `box3/adapter/main.py` in-process with the engine replaced (`adapter._client.post` / `.send`),
like test_18 and test_22, so it proves the code WITHOUT the live adapter, which keeps running the version it was
last kickstarted on. Prompts are sized with the adapter's own counter (`_count_text_tokens`) over the installed
tokenizers - the replica's Qwen3.8 and omni's Nemotron - and a row skips where that model is not installed.
"""
import asyncio
import json
import time
import sys
from pathlib import Path

import pytest

from conftest import MODEL_DIR, REPLICA_MODEL_DIR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test

REPLICA_CEILING = 32768
OMNI_CEILING = 262144
# Natural text for the bulk of a prompt; " ok" tops it up to the exact size (one token each, on both tokenizers).
PARAGRAPH = ("The replica on this Mac answers when Box 1 is down. It is slower than the primary and its context "
             "is shorter, so a long conversation that falls over to it must still be answered, not refused. ")
INSTRUCTION = "Reply with the single word ready."


class _Req:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


class _EngineReply:
    """Enough of an httpx.Response for `_post_engine`."""
    status_code = 200

    def json(self):
        return {"id": "x", "created": 1, "model": "m", "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ready"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


_tokenizers: dict[str, object] = {}


def _use_model(monkeypatch, model_dir: Path, ceiling: int):
    """The engine's model and the adapter's counter for `model_dir`, at `ceiling`."""
    tok_file = model_dir / "tokenizer.json"
    if not tok_file.exists():
        pytest.skip(f"no tokenizer to size prompts with at {tok_file}")
    if str(model_dir) not in _tokenizers:
        from tokenizers import Tokenizer
        _tokenizers[str(model_dir)] = Tokenizer.from_file(str(tok_file))
    monkeypatch.setattr(adapter, "_tokenizer", _tokenizers[str(model_dir)])
    monkeypatch.setitem(adapter._state, "engine_model", str(model_dir))
    monkeypatch.setattr(adapter, "MAX_CONTEXT", ceiling)


@pytest.fixture(autouse=True)
def isolate_adapter_state(monkeypatch):
    """`main` is imported once per session: hand its state back, the valve at its default, the counter at 0."""
    state, jobs = dict(adapter._state), dict(adapter._jobs)
    monkeypatch.setattr(adapter, "MIN_ANSWER_TOKENS", 512)
    monkeypatch.setitem(adapter._state, "max_tokens_clamped", 0)
    yield
    adapter._state.clear(); adapter._state.update(state)
    adapter._jobs.clear(); adapter._jobs.update(jobs)
    if adapter._sem._value != adapter.MAX_INFLIGHT:
        adapter._sem = asyncio.Semaphore(adapter.MAX_INFLIGHT)


@pytest.fixture
def replica(monkeypatch):
    _use_model(monkeypatch, REPLICA_MODEL_DIR, REPLICA_CEILING)


@pytest.fixture
def omni(monkeypatch):
    _use_model(monkeypatch, MODEL_DIR, OMNI_CEILING)


def _messages(n_text: int) -> list:
    """Messages whose `_count_text_tokens` is exactly `n_text`: a system turn of repeated paragraphs, then a user
    turn of a " ok" top-up part and the instruction (parts are counted one by one, so the sum is exact)."""
    fixed = adapter._count_text_tokens([{"role": "user", "content": INSTRUCTION}])
    para = adapter._count_text_tokens([{"role": "system", "content": PARAGRAPH}])
    system = PARAGRAPH * max(0, (n_text - fixed) // para - 1)
    rest = n_text - fixed - adapter._count_text_tokens([{"role": "system", "content": system}])
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": " ok" * rest},
                                         {"type": "text", "text": INSTRUCTION}]}]
    assert adapter._count_text_tokens(msgs) == n_text
    return msgs


def _body(n_text: int, **extra) -> dict:
    return {"model": adapter.SERVED_NAME, "messages": _messages(n_text), **extra}


def _fake_post(monkeypatch) -> list:
    """Replace the engine: every body `_post_engine` sends is recorded and answered 200."""
    sent = []

    async def post(url, json=None, **kw):
        sent.append(json)
        return _EngineReply()

    monkeypatch.setattr(adapter._client, "post", post)
    return sent


def _complete(body):
    return asyncio.run(adapter.chat_completions(_Req(body)))


def _refusal(body) -> adapter.HTTPException:
    with pytest.raises(adapter.HTTPException) as excinfo:
        _complete(body)
    return excinfo.value


# ---------------------------------------------------------------- the clamp, non-streaming


def test_a_prompt_that_fits_has_an_over_budget_max_tokens_clamped(replica, monkeypatch):
    sent = _fake_post(monkeypatch)
    out = _complete(_body(30000, max_tokens=8000))
    assert out.status_code == 200
    assert sent[0]["max_tokens"] == REPLICA_CEILING - 30000 == 2768
    assert out.headers["X-Feiwa-Max-Tokens-Clamped"] == "8000->2768"
    usage = json.loads(out.body)["usage"]
    assert usage["max_tokens_clamped"] == {"requested": 8000, "clamped": 2768, "prompt_text_tokens": 30000,
                                           "context_ceiling": REPLICA_CEILING}
    assert usage["prompt_tokens"] == 1, "the engine's own usage fields must be kept"
    assert adapter._state["max_tokens_clamped"] == 1


def test_a_max_tokens_within_the_budget_is_left_alone(replica, monkeypatch):
    sent = _fake_post(monkeypatch)
    body = _body(1000, max_tokens=8000)
    out = _complete(body)
    assert out.status_code == 200
    assert sent[0]["max_tokens"] == 8000
    assert "X-Feiwa-Max-Tokens-Clamped" not in out.headers
    assert "max_tokens_clamped" not in json.loads(out.body)["usage"]
    assert adapter._state["max_tokens_clamped"] == 0
    # Byte-identical to what the adapter sends with no ceiling in the way at all.
    monkeypatch.setattr(adapter, "MAX_CONTEXT", 10 ** 9)
    assert json.dumps(asyncio.run(adapter._normalize_body(body, []))) == json.dumps(sent[0])


@pytest.mark.parametrize("n_text, clamped", [(27130, 5638), (29480, 3288), (29690, 3078)])
def test_box2s_three_fallover_turns_are_answered(replica, monkeypatch, n_text, clamped):
    sent = _fake_post(monkeypatch)
    out = _complete(_body(n_text, max_tokens=8000))
    assert out.status_code == 200
    assert sent[0]["max_tokens"] == clamped
    assert out.headers["X-Feiwa-Max-Tokens-Clamped"] == f"8000->{clamped}"


def test_an_absent_max_tokens_is_clamped_below_the_engine_default(replica, monkeypatch):
    """No max_tokens: the engine would generate up to its own default (2048), past the ceiling here."""
    assert adapter.ENGINE_DEFAULT_MAX_TOKENS == 2048
    sent = _fake_post(monkeypatch)
    out = _complete(_body(31000))
    assert sent[0]["max_tokens"] == 1768
    assert out.headers["X-Feiwa-Max-Tokens-Clamped"] == "2048->1768"
    assert json.loads(out.body)["usage"]["max_tokens_clamped"]["requested"] is None
    assert adapter._state["max_tokens_clamped"] == 1


def test_an_absent_max_tokens_within_the_default_stays_absent(replica, monkeypatch):
    sent = _fake_post(monkeypatch)
    out = _complete(_body(1000))
    assert "max_tokens" not in sent[0]
    assert "X-Feiwa-Max-Tokens-Clamped" not in out.headers
    assert adapter._state["max_tokens_clamped"] == 0


def test_the_mlx_vlm_default_is_still_2048():
    """ENGINE_DEFAULT_MAX_TOKENS mirrors mlx-vlm's own; an upgrade that moves it must move the adapter too."""
    common = pytest.importorskip("mlx_vlm.generate.common")
    assert common.DEFAULT_MAX_TOKENS == adapter.ENGINE_DEFAULT_MAX_TOKENS


# ---------------------------------------------------------------- the 400 that stays


def test_a_prompt_that_cannot_leave_the_minimum_answer_is_still_refused(replica, monkeypatch):
    sent = _fake_post(monkeypatch)
    e = _refusal(_body(REPLICA_CEILING - 511, max_tokens=8000))
    assert e.status_code == 400
    assert e.detail["error"] == "prompt too long"
    assert e.detail["prompt_text_tokens"] == 32257 and e.detail["max_tokens"] == 8000
    assert e.detail["context_ceiling"] == REPLICA_CEILING and e.detail["min_answer_tokens"] == 512
    assert "32,768" in e.detail["hint"] and "262,144" not in e.detail["hint"]
    assert sent == [] and adapter._state["max_tokens_clamped"] == 0


def test_the_boundary_prompt_gets_exactly_the_minimum_answer(replica, monkeypatch):
    sent = _fake_post(monkeypatch)
    out = _complete(_body(REPLICA_CEILING - 512, max_tokens=8000))
    assert out.status_code == 200 and sent[0]["max_tokens"] == 512


def test_the_valve_moves_the_refusal_boundary(replica, monkeypatch):
    sent = _fake_post(monkeypatch)
    body = _body(29000, max_tokens=8000)
    monkeypatch.setattr(adapter, "MIN_ANSWER_TOKENS", 4096)
    e = _refusal(body)
    assert e.status_code == 400 and e.detail["min_answer_tokens"] == 4096 and "4,096" in e.detail["hint"]
    monkeypatch.setattr(adapter, "MIN_ANSWER_TOKENS", 512)
    assert _complete(body).status_code == 200 and sent[0]["max_tokens"] == 3768


def test_without_a_tokenizer_nothing_is_refused_or_clamped(monkeypatch, tmp_path):
    """`_count_text_tokens` answers -1 when it has nothing to count with: the body goes out as sent."""
    monkeypatch.setattr(adapter, "_tokenizer", None)
    monkeypatch.setitem(adapter._state, "engine_model", str(tmp_path))
    monkeypatch.setattr(adapter, "MAX_CONTEXT", REPLICA_CEILING)
    out = asyncio.run(adapter._normalize_body(
        {"model": adapter.SERVED_NAME, "max_tokens": 10 ** 6, "messages": [{"role": "user", "content": "hi"}]}, []))
    assert out["max_tokens"] == 10 ** 6 and adapter._state["max_tokens_clamped"] == 0


# ---------------------------------------------------------------- omni's ceiling, the same logic


def test_omni_clamps_at_its_own_ceiling(omni, monkeypatch):
    sent = _fake_post(monkeypatch)
    out = _complete(_body(OMNI_CEILING - 1000, max_tokens=8000))
    assert out.status_code == 200 and sent[0]["max_tokens"] == 1000
    assert out.headers["X-Feiwa-Max-Tokens-Clamped"] == "8000->1000"
    e = _refusal(_body(OMNI_CEILING - 100, max_tokens=8))
    assert e.status_code == 400 and "262,144" in e.detail["hint"]


# ---------------------------------------------------------------- the other two paths, and /health


def test_the_streaming_path_carries_the_clamp(replica, monkeypatch):
    sent = []

    class _Stream:
        status_code = 200

        async def aiter_lines(self):
            yield 'data: {"choices": [{"index": 0, "delta": {"content": "ready"}}]}'
            yield ('data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], '
                   '"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}')
            yield "data: [DONE]"

        async def aclose(self):
            pass

    async def send(req, **kw):
        sent.append(json.loads(req.content))
        return _Stream()

    monkeypatch.setattr(adapter._client, "send", send)

    async def run():
        resp = await adapter.chat_completions(_Req(_body(29690, max_tokens=8000, stream=True)))
        return resp, [c if isinstance(c, str) else c.decode() async for c in resp.body_iterator]

    resp, frames = asyncio.run(run())
    assert sent[0]["max_tokens"] == 3078
    assert resp.headers["X-Feiwa-Max-Tokens-Clamped"] == "8000->3078"
    assert resp.headers["Cache-Control"] == "no-cache", "the SSE headers must be kept"
    usage = [json.loads(f[5:])["usage"] for f in frames if '"usage"' in f]
    assert usage and usage[0]["max_tokens_clamped"]["clamped"] == 3078
    assert any("ready" in f for f in frames)


def test_the_job_path_records_the_clamp(replica, monkeypatch):
    sent = _fake_post(monkeypatch)
    jid = "job-clamp"
    adapter._jobs[jid] = {"id": jid, "status": "queued", "created": time.time(), "result": None, "error": None}
    asyncio.run(adapter._run_job(jid, _body(27130, max_tokens=8000)))
    job = adapter._jobs[jid]
    assert job["status"] == "done", job["error"]
    assert sent[0]["max_tokens"] == 5638
    assert job["result"]["usage"]["max_tokens_clamped"] == {
        "requested": 8000, "clamped": 5638, "prompt_text_tokens": 27130, "context_ceiling": REPLICA_CEILING}


def test_health_counts_the_clamps(replica, monkeypatch):
    _fake_post(monkeypatch)
    _complete(_body(30000, max_tokens=8000))
    _complete(_body(1000, max_tokens=8000))

    async def probe():
        return {"loaded_model": str(REPLICA_MODEL_DIR)}

    monkeypatch.setattr(adapter, "_engine_health", probe)
    h = asyncio.run(adapter.health())
    assert h["max_tokens_clamped"] == 1 and h["min_answer_tokens"] == 512
    assert h["context_ceiling"] == REPLICA_CEILING

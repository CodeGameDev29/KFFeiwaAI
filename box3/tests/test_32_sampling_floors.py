"""


The adapter now sends every engine call with temperature at least OMNI_SAMPLING_TEMPERATURE_FLOOR (0.3; absent or
non-numeric -> 0.3) and, when the caller sent no repetition_penalty, OMNI_SAMPLING_REPETITION_PENALTY (1.05) over
OMNI_SAMPLING_REPETITION_CONTEXT (256) tokens unless the caller sent its own context size. A caller's own penalty (1.0
included) is kept. Valve OMNI_SAMPLING_FLOORS (default on); per request `sampling_floors: "on"|"off"` (or the header
X-Feiwa-Sampling-Floors, the body winning) overrides it; anything else is a 400 at the door. Reported as
`usage.feiwa_sampling`, the header `X-Feiwa-Sampling-Floors`, and /health `sampling_floors`.

Sections: (1) what the engine is sent, in-process with the engine replaced - temperature, penalty, override, valve,
the prompt untouched; (2) reporting on every path - chat, stream, chunked, job, /health; (3) the loop guard under the
floors. All three run in-process and touch no live adapter or engine. (The private tree's section 4, a live row
against a recorded trial request, is not part of the public export.)
"""
import asyncio
import base64
import copy
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from starlette.datastructures import Headers

from conftest import BOX3_HOME, ENGINE_URL, REPLICA_URL, make_audio_fixture, record_measurement, require_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test

FIELD = "sampling_floors"
HEADER = "X-Feiwa-Sampling-Floors"
USAGE = "feiwa_sampling"
PROMPT = "Describe what happens in this video, then write about 150 words on what the two people do next."
CLEAN_TEXT = ("The clip shows two people talking in a dim room. Afterwards they sit by the window and talk "
              "quietly about the evening, the city lights moving across their faces.")
# A recorded-loop stand-in: an exactly periodic tail run to max_tokens.
LOOP_CYCLE = ("They are walking. They are talking. They are laughing a lot. They are falling asleep. "
              "They are dreaming. They are waking up. They are getting out of bed. ")
LOOP_TEXT = "The two figures stand on either side of the table. " + LOOP_CYCLE * 14


# ---------------------------------------------------------------- in-process helpers (as in the loop-guard suite)


class _Req:
    def __init__(self, body, headers=None):
        self._body = body
        self.headers = Headers(headers=headers or {})

    async def json(self):
        return copy.deepcopy(self._body)


class _EngineReply:
    def __init__(self, content=CLEAN_TEXT, finish="stop", status=200, completion_tokens=None):
        self.status_code = status
        self._content, self._finish = content, finish
        self._ct = completion_tokens if completion_tokens is not None else (900 if finish == "length" else 40)

    def json(self):
        if self.status_code >= 400:
            return {"error": "engine boom"}
        return {"id": "x", "created": 1, "model": "m", "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": self._content},
                             "finish_reason": self._finish}],
                "usage": {"prompt_tokens": 10, "completion_tokens": self._ct, "total_tokens": 10 + self._ct}}


COUNTERS = ("sampling_floors_temperature", "sampling_floors_penalty", "sampling_floors_overridden",
            "loop_guard_detections", "loop_guard_retries_ok", "loop_guard_truncated", "loop_guard_stream_cuts")


@pytest.fixture(autouse=True)
def isolate_adapter_state(monkeypatch):
    state, jobs = dict(adapter._state), dict(adapter._jobs)
    monkeypatch.setitem(adapter._state, "engine_model", "/fake/model")
    for k in COUNTERS:
        monkeypatch.setitem(adapter._state, k, 0)
    monkeypatch.setattr(adapter, "SAMPLING_FLOORS_ENABLED", True)
    monkeypatch.setattr(adapter, "LOOP_GUARD_ENABLED", True)
    yield
    adapter._state.clear(); adapter._state.update(state)
    adapter._jobs.clear(); adapter._jobs.update(jobs)
    if adapter._sem._value != adapter.MAX_INFLIGHT:
        adapter._sem = asyncio.Semaphore(adapter.MAX_INFLIGHT)


def _engine(monkeypatch, *replies):
    """The engine replaced: answers `replies` in order (the last one repeats); every body posted is recorded."""
    sent, queue = [], list(replies or (_EngineReply(),))

    async def post(url, json=None, **kw):
        sent.append(copy.deepcopy(json))
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(adapter._client, "post", post)
    return sent


def _body(**extra):
    """The loop-guard suite's request, minus the sampling: each row adds the temperature / penalty it is about."""
    return {"model": adapter.SERVED_NAME, "max_tokens": 900, "seed": 7, "top_p": 0.9,
            "messages": [{"role": "user", "content": PROMPT}], **extra}


def _complete(body, headers=None):
    return asyncio.run(adapter.chat_completions(_Req(body, headers)))


def _json(resp):
    return json.loads(resp.body)


def _sent_one(monkeypatch, body, headers=None):
    """The one body the engine received for `body`, and the adapter's response."""
    sent = _engine(monkeypatch, _EngineReply())
    resp = _complete(body, headers)
    assert resp.status_code == 200 and len(sent) == 1, (resp.status_code, sent)
    return sent[0], resp


# ---------------------------------------------------------------- 1. what the engine is sent


def test_an_absent_temperature_is_sent_as_the_floor(monkeypatch):
    sent, _ = _sent_one(monkeypatch, _body())
    assert sent["temperature"] == 0.3
    assert adapter._state["sampling_floors_temperature"] == 1


def test_temperature_zero_is_raised_to_the_floor(monkeypatch):
    sent, _ = _sent_one(monkeypatch, _body(temperature=0))
    assert sent["temperature"] == 0.3


def test_temperature_0_2_is_raised_to_the_floor(monkeypatch):
    sent, _ = _sent_one(monkeypatch, _body(temperature=0.2))
    assert sent["temperature"] == 0.3


def test_temperature_exactly_at_the_floor_is_kept(monkeypatch):
    sent, resp = _sent_one(monkeypatch, _body(temperature=0.3))
    assert sent["temperature"] == 0.3
    assert _json(resp)["usage"][USAGE]["temperature_floored"] is False
    assert adapter._state["sampling_floors_temperature"] == 0


def test_temperature_above_the_floor_is_kept(monkeypatch):
    sent, _ = _sent_one(monkeypatch, _body(temperature=0.7))
    assert sent["temperature"] == 0.7
    assert adapter._state["sampling_floors_temperature"] == 0


def test_a_non_numeric_temperature_is_sent_as_the_floor(monkeypatch):
    sent, resp = _sent_one(monkeypatch, _body(temperature="abc"))
    assert sent["temperature"] == 0.3
    assert _json(resp)["usage"][USAGE]["temperature_floored"] is True


def test_an_absent_penalty_gets_the_default_and_the_256_token_window(monkeypatch):
    sent, _ = _sent_one(monkeypatch, _body(temperature=0.7))
    assert sent["repetition_penalty"] == 1.05 and sent["repetition_context_size"] == 256
    assert adapter._state["sampling_floors_penalty"] == 1


def test_a_callers_penalty_of_1_0_is_kept_and_no_window_is_added(monkeypatch):
    sent, resp = _sent_one(monkeypatch, _body(temperature=0.7, repetition_penalty=1.0))
    assert sent["repetition_penalty"] == 1.0 and "repetition_context_size" not in sent
    assert _json(resp)["usage"][USAGE]["penalty_defaulted"] is False
    assert adapter._state["sampling_floors_penalty"] == 0


def test_a_callers_penalty_and_window_are_kept_as_sent(monkeypatch):
    sent, _ = _sent_one(monkeypatch, _body(temperature=0.7, repetition_penalty=1.3, repetition_context_size=64))
    assert (sent["repetition_penalty"], sent["repetition_context_size"]) == (1.3, 64)


def test_a_callers_window_without_a_penalty_is_kept_beside_the_default_penalty(monkeypatch):
    sent, _ = _sent_one(monkeypatch, _body(repetition_context_size=64))
    assert (sent["repetition_penalty"], sent["repetition_context_size"]) == (1.05, 64)


@pytest.mark.parametrize("raw", ["off", " OFF ", False], ids=["off", "padded-upper", "false"])
def test_the_body_field_off_sends_the_callers_sampling_as_sent(monkeypatch, raw):
    sent, resp = _sent_one(monkeypatch, _body(**{FIELD: raw}))
    assert "temperature" not in sent, "no temperature key is added when the caller sent none"
    assert "repetition_penalty" not in sent and "repetition_context_size" not in sent
    assert FIELD not in sent, "the field never reaches the engine"
    out = _json(resp)
    assert out["usage"][USAGE] == {"floors": "off", "temperature": None, "repetition_penalty": None,
                                   "repetition_context_size": None, "temperature_floored": False,
                                   "penalty_defaulted": False}
    assert resp.headers[HEADER] == "off"
    assert adapter._state["sampling_floors_overridden"] == 1
    assert (adapter._state["sampling_floors_temperature"], adapter._state["sampling_floors_penalty"]) == (0, 0)


def test_the_body_field_off_keeps_a_low_temperature_the_caller_sent(monkeypatch):
    sent, _ = _sent_one(monkeypatch, _body(temperature=0.2, **{FIELD: "off"}))
    assert sent["temperature"] == 0.2 and "repetition_penalty" not in sent


@pytest.mark.parametrize("raw", ["maybe", "1", 3])
def test_a_bad_body_field_is_a_400_at_the_door_on_chat_and_jobs(monkeypatch, raw):
    sent = _engine(monkeypatch, _EngineReply())
    with pytest.raises(adapter.HTTPException) as e:
        _complete(_body(**{FIELD: raw}))
    assert e.value.status_code == 400 and FIELD in str(e.value.detail)
    jobs_before = dict(adapter._jobs)
    with pytest.raises(adapter.HTTPException) as e:
        asyncio.run(adapter.submit_job(_Req(_body(**{FIELD: raw}))))
    assert e.value.status_code == 400
    assert adapter._jobs == jobs_before, "no job is queued"
    assert sent == [], "the engine is never called"


def test_the_header_off_works_alone(monkeypatch):
    sent, resp = _sent_one(monkeypatch, _body(temperature=0.2), headers={HEADER: "off"})
    assert sent["temperature"] == 0.2 and "repetition_penalty" not in sent
    assert resp.headers[HEADER] == "off"


def test_the_body_field_wins_over_the_header(monkeypatch):
    sent, resp = _sent_one(monkeypatch, _body(temperature=0.2, **{FIELD: "on"}), headers={HEADER: "off"})
    assert sent["temperature"] == 0.3 and resp.headers[HEADER] == "on"


def test_a_bad_header_is_a_400_at_the_door(monkeypatch):
    sent = _engine(monkeypatch, _EngineReply())
    with pytest.raises(adapter.HTTPException) as e:
        _complete(_body(), headers={HEADER: "maybe"})
    assert e.value.status_code == 400 and HEADER in str(e.value.detail)
    assert sent == []


@pytest.mark.parametrize("raw, served, expected", [
    (None, "omni", True), ("", "omni", True), ("   ", "omni", True),      # unset: omni's floors are on
    (None, "primary", False), ("", "primary", False),                      # unset: the replica keeps the caller's sampling
    ("1", "primary", True), ("on", "primary", True), ("yes", "primary", True),   # set: explicit for either instance
    ("0", "omni", False), ("off", "omni", False), (" FALSE ", "omni", False), ("no", "omni", False),
], ids=lambda v: repr(v))
def test_the_valve_defaults_to_omni_only_and_an_explicit_value_wins(raw, served, expected):
    assert adapter._sampling_floors_default(raw, served) is expected


def test_valve_off_leaves_the_sampling_untouched(monkeypatch):
    monkeypatch.setattr(adapter, "SAMPLING_FLOORS_ENABLED", False)
    sent, resp = _sent_one(monkeypatch, _body(temperature=0.2))
    assert sent["temperature"] == 0.2 and "repetition_penalty" not in sent
    assert resp.headers[HEADER] == "off" and _json(resp)["usage"][USAGE]["floors"] == "off"
    assert adapter._state["sampling_floors_overridden"] == 0, "the valve, not the request, said off"


def test_the_body_field_on_beats_the_valve_off(monkeypatch):
    monkeypatch.setattr(adapter, "SAMPLING_FLOORS_ENABLED", False)
    sent, resp = _sent_one(monkeypatch, _body(temperature=0.2, **{FIELD: "on"}))
    assert sent["temperature"] == 0.3 and sent["repetition_penalty"] == 1.05
    assert resp.headers[HEADER] == "on"


def test_the_messages_are_byte_identical_with_floors_on_and_off(monkeypatch):
    """Floors touch sampling, never the prompt: a system message and a multi-part user turn."""
    def body(floors):
        return {"model": adapter.SERVED_NAME, "max_tokens": 900, "temperature": 0.2,
                FIELD: floors, "messages": [
                    {"role": "system", "content": "You are a careful narrator."},
                    {"role": "user", "content": [{"type": "text", "text": PROMPT}]},
                    {"role": "assistant", "content": "Understood."},
                    {"role": "user", "content": "Go on."}]}
    on, _ = _sent_one(monkeypatch, body("on"))
    off, _ = _sent_one(monkeypatch, body("off"))
    assert json.dumps(on["messages"], sort_keys=True) == json.dumps(off["messages"], sort_keys=True)
    assert on["max_tokens"] == off["max_tokens"] == 900
    sampling = ("temperature", "repetition_penalty", "repetition_context_size")
    assert {k: v for k, v in on.items() if k not in sampling} == {k: v for k, v in off.items() if k not in sampling}
    assert (on["temperature"], off["temperature"]) == (0.3, 0.2)


# ---------------------------------------------------------------- 2. reporting on every path


def test_the_non_stream_answer_reports_what_was_sent(monkeypatch):
    sent, resp = _sent_one(monkeypatch, _body(temperature=0.2))
    out = _json(resp)
    assert out["usage"][USAGE] == {"floors": "on", "temperature": 0.3, "repetition_penalty": 1.05,
                                   "repetition_context_size": 256, "temperature_floored": True,
                                   "penalty_defaulted": True}
    assert {k: sent[k] for k in ("temperature", "repetition_penalty", "repetition_context_size")} == {
        k: out["usage"][USAGE][k] for k in ("temperature", "repetition_penalty", "repetition_context_size")}
    assert out["usage"]["completion_tokens"] == 40, "the engine's own counts are kept"
    assert resp.headers[HEADER] == "on"


def test_the_pure_report_agrees_with_what_normalize_sends(monkeypatch):
    for extra in ({}, {"temperature": 0.9}, {"repetition_penalty": 1.0}, {FIELD: "off", "temperature": 0.1}):
        sent, resp = _sent_one(monkeypatch, _body(**extra))
        assert adapter._sampling_report(_body(**extra)) == _json(resp)["usage"][USAGE], extra


def _stream(monkeypatch, lines, body):
    """The loop-guard suite's stream fake, recording the body the engine was sent."""
    state = {"closed": 0, "pulled": 0, "sent": None}

    class _Stream:
        status_code = 200

        async def aiter_lines(self):
            for line in lines:
                state["pulled"] += 1
                yield line

        async def aclose(self):
            state["closed"] += 1

    async def send(req, **kw):
        state["sent"] = json.loads(req.content)
        return _Stream()

    monkeypatch.setattr(adapter._client, "send", send)

    async def run():
        resp = await adapter.chat_completions(_Req(body))
        return resp, [c if isinstance(c, str) else c.decode() async for c in resp.body_iterator]

    resp, frames = asyncio.run(run())
    return resp, frames, state


def _sse_lines(text, size=12):
    lines = []
    for i in range(0, len(text), size):
        chunk = {"id": "c1", "object": "chat.completion.chunk", "created": 5, "model": "omni",
                 "choices": [{"index": 0, "delta": {"content": text[i:i + size]}, "finish_reason": None}]}
        lines += ["data: " + json.dumps(chunk), ""]
    tail = {"id": "c1", "object": "chat.completion.chunk", "created": 5, "model": "omni",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 40, "total_tokens": 50}}
    return lines + ["data: " + json.dumps(tail), "", "data: [DONE]", ""]


def test_the_stream_is_floored_and_its_usage_chunk_reports_it(monkeypatch):
    resp, frames, state = _stream(monkeypatch, _sse_lines(CLEAN_TEXT), _body(stream=True, temperature=0.2))
    assert state["sent"]["temperature"] == 0.3 and state["sent"]["repetition_penalty"] == 1.05
    assert state["sent"]["repetition_context_size"] == 256 and FIELD not in state["sent"]
    usage = [json.loads(f[5:])["usage"] for f in frames if f.startswith("data: {") and '"usage"' in f]
    assert len(usage) == 1 and usage[0][USAGE]["floors"] == "on" and usage[0][USAGE]["temperature"] == 0.3
    assert resp.headers[HEADER] == "on"


def test_a_stream_cut_for_a_loop_reports_the_floors_too(monkeypatch):
    resp, frames, _ = _stream(monkeypatch, _sse_lines(LOOP_TEXT), _body(stream=True, temperature=0.2))
    final = json.loads(frames[-2][5:])
    assert final["usage"]["loop_guard"]["action"] == "stream_cut"
    assert final["usage"][USAGE]["temperature"] == 0.3


def _chunked_audio(monkeypatch):
    wav = make_audio_fixture()
    monkeypatch.setattr(adapter, "_split_wav", lambda path, tmp: [(0.0, 300.0, wav), (300.0, 600.0, wav)])
    content = [{"type": "input_audio", "input_audio": {"data": base64.b64encode(wav.read_bytes()).decode(),
                                                        "format": "wav"}},
               {"type": "text", "text": "Summarise what is said."}]
    return wav, content


def test_every_chunked_segment_and_the_summary_are_floored_and_reported(monkeypatch):
    sent = _engine(monkeypatch, _EngineReply())
    wav, content = _chunked_audio(monkeypatch)
    body = _body(temperature=0.2, messages=[{"role": "user", "content": content}])
    result = asyncio.run(adapter._complete_chunked(body, [(0, 0, "audio", wav, 600.0)], []))
    assert len(sent) == 3, "two segments and the summarize step"
    for b in sent:
        assert (b["temperature"], b["repetition_penalty"], b["repetition_context_size"]) == (0.3, 1.05, 256)
        assert FIELD not in b
    assert result["usage"][USAGE] == adapter._sampling_report(body)
    assert result["usage"][USAGE]["temperature"] == 0.3


def test_a_chunked_request_with_floors_off_is_sent_as_is_and_reports_off(monkeypatch):
    sent = _engine(monkeypatch, _EngineReply())
    wav, content = _chunked_audio(monkeypatch)
    body = _body(temperature=0.2, messages=[{"role": "user", "content": content}], **{FIELD: "off"})
    result = asyncio.run(adapter._complete_chunked(body, [(0, 0, "audio", wav, 600.0)], []))
    assert [b["temperature"] for b in sent] == [0.2, 0.2, 0.2]
    assert all("repetition_penalty" not in b for b in sent)
    assert result["usage"][USAGE]["floors"] == "off"


def test_the_chunked_chat_response_carries_the_header(monkeypatch):
    _engine(monkeypatch, _EngineReply())
    wav, content = _chunked_audio(monkeypatch)

    async def plan(body, tmp):
        return body, [(0, 0, "audio", wav, 600.0)]

    monkeypatch.setattr(adapter, "_plan_chunks", plan)
    resp = _complete(_body(temperature=0.2, messages=[{"role": "user", "content": content}]))
    assert resp.headers[HEADER] == "on" and resp.headers["X-Feiwa-Loop-Guard"] == "on"
    assert _json(resp)["usage"][USAGE]["temperature"] == 0.3


def test_the_job_path_is_floored_and_its_result_reports_it(monkeypatch):
    sent = _engine(monkeypatch, _EngineReply())
    jid = "job-floors"
    adapter._jobs[jid] = {"id": jid, "status": "queued", "created": 0.0, "result": None, "error": None}
    asyncio.run(adapter._run_job(jid, _body(temperature=0.1)))
    job = adapter._jobs[jid]
    assert job["status"] == "done", job["error"]
    assert len(sent) == 1 and sent[0]["temperature"] == 0.3 and sent[0]["repetition_penalty"] == 1.05
    assert job["result"]["usage"][USAGE]["floors"] == "on"
    assert job["result"]["usage"][USAGE]["temperature"] == 0.3


def test_health_reports_the_block_with_its_counters(monkeypatch):
    _engine(monkeypatch, _EngineReply())
    _complete(_body(temperature=0.2))                          # temperature floored + penalty added
    _complete(_body(temperature=0.8, repetition_penalty=1.0))  # nothing changed
    _complete(_body(**{FIELD: "off"}))                         # overridden

    async def probe():
        return {"loaded_model": "/fake/model"}

    monkeypatch.setattr(adapter, "_engine_health", probe)
    h = asyncio.run(adapter.health())
    assert h["sampling_floors"] == {"enabled": True, "temperature_floor": 0.3, "repetition_penalty": 1.05,
                                    "repetition_context_size": 256, "applied_temperature": 1,
                                    "applied_penalty": 1, "overridden": 1}


# ---------------------------------------------------------------- 3. the loop guard under the floors


def test_the_loop_guards_re_ask_keeps_its_own_sampling_under_the_floors(monkeypatch):
    sent = _engine(monkeypatch, _EngineReply(LOOP_TEXT, "length"), _EngineReply(CLEAN_TEXT))
    out = _json(_complete(_body(temperature=0.2)))
    assert len(sent) == 2
    first, retry = sent
    assert (first["temperature"], first["repetition_penalty"], first["repetition_context_size"]) == (0.3, 1.05, 256)
    assert (retry["temperature"], retry["repetition_penalty"], retry["repetition_context_size"]) == (0.6, 1.1, 256)
    assert retry["messages"] == first["messages"]
    assert out["usage"]["loop_guard"]["retry"] == {"temperature": 0.6, "repetition_penalty": 1.1,
                                                   "repetition_context_size": 256}
    assert out["usage"][USAGE]["temperature"] == 0.3, "the report is the first call's, what the caller's ask became"


def test_a_looping_first_attempt_under_the_floors_is_still_re_asked(monkeypatch):
    """The floors do not disable the guard: a loop at 0.3 / 1.05 is re-asked once, else cut."""
    sent = _engine(monkeypatch, _EngineReply(LOOP_TEXT, "length"))
    resp = _complete(_body())
    out = _json(resp)
    assert len(sent) == 2 and sent[0]["temperature"] == 0.3
    assert out["usage"]["loop_guard"]["action"] == "truncated"
    assert out["choices"][0]["finish_reason"] == "stop"
    assert resp.headers["X-Feiwa-Loop-Guard"] == "on" and resp.headers[HEADER] == "on"
    assert adapter._state["loop_guard_detections"] == 1

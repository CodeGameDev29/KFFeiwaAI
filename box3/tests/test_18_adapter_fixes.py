"""


What is covered, one failure each:
  - the streaming branch leaked a permit on an engine 4xx and on a connection error;
  - `_run_job` caught BaseException-minus-the-obvious, so an unexpected TypeError left a job
    `running` for ever;
  - the idle unloader decided on a reading taken before an awaited health probe;
  - a bad base64 attachment was an unhandled binascii.Error (HTTP 500);
  - one failed segment threw away every other segment of a long recording;
  - a 121 s clip was cut into 120 s + 1 s;
  - /v1/jobs accepted an unbounded number of jobs;
  - a chunked `stream: true` request sent nothing for minutes, so proxies dropped it.
"""
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from conftest import ADAPTER_OLD_CODE_REASON, OMNI_URL, adapter_running_current_code, http_status

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test


class _Req:
    """The only thing chat_completions/submit_job use of a Starlette Request."""

    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


class _Response:
    """Enough of an httpx.Response for the paths under test."""

    def __init__(self, status_code, body=b'{"error": "nope"}'):
        self.status_code = status_code
        self.text = body.decode(errors="replace")
        self._body = body
        self.closed = False

    async def aread(self):
        return self._body

    async def aclose(self):
        self.closed = True


@pytest.fixture(autouse=True)
def isolate_adapter_state():
    """`main` is imported once per session (test_17 and test_45 use it too): hand it back."""
    state, jobs = dict(adapter._state), dict(adapter._jobs)
    yield
    adapter._state.clear(); adapter._state.update(state)
    adapter._jobs.clear(); adapter._jobs.update(jobs)
    adapter._unloading.clear()
    if adapter._sem._value != adapter.MAX_INFLIGHT:   # a leak here would poison the whole session
        adapter._sem = asyncio.Semaphore(adapter.MAX_INFLIGHT)


def _stream_body():
    return {"model": adapter.SERVED_NAME, "stream": True, "max_tokens": 8,
            "messages": [{"role": "user", "content": "hello"}]}


def _permits_all_free():
    return adapter._state["inflight"] == 0 and adapter._sem._value == adapter.MAX_INFLIGHT


# ---------------------------------------------------------------- 1. streaming permit leak


def test_streaming_engine_4xx_releases_the_permit(monkeypatch):
    """The engine answering 4xx on a streamed request returned that status straight from inside
    the `finally: if not stream` guard — so the permit taken by `_acquire` was never given back.
    Four such errors and MAX_INFLIGHT=4 is exhausted for the life of the process."""
    monkeypatch.setitem(adapter._state, "engine_model", "/fake/model")
    resp = _Response(422)

    async def fake_send(req, **kw):
        return resp

    monkeypatch.setattr(adapter._client, "send", fake_send)
    out = asyncio.run(adapter.chat_completions(_Req(_stream_body())))
    assert out.status_code == 422
    assert resp.closed, "the engine response was not closed"
    assert _permits_all_free(), (
        f"inflight={adapter._state['inflight']}, semaphore={adapter._sem._value} of "
        f"{adapter.MAX_INFLIGHT} — the streaming 4xx path kept a permit")


def test_streaming_connect_error_is_a_502_and_releases_the_permit(monkeypatch):
    """`_client.send` raising was not wrapped at all on the streaming branch: the caller got a
    500 with a traceback instead of the non-streaming branch's 502, and lost a permit too."""
    monkeypatch.setitem(adapter._state, "engine_model", "/fake/model")

    async def boom(req, **kw):
        raise adapter.httpx.ConnectError("[Errno 61] Connection refused")

    monkeypatch.setattr(adapter._client, "send", boom)
    with pytest.raises(adapter.HTTPException) as excinfo:
        asyncio.run(adapter.chat_completions(_Req(_stream_body())))
    assert excinfo.value.status_code == 502, excinfo.value.detail
    assert "Connection refused" in str(excinfo.value.detail)
    assert _permits_all_free(), "the streaming connect-error path kept a permit"


# ---------------------------------------------------------------- 2. jobs never stuck `running`


def test_run_job_records_an_unexpected_typeerror(monkeypatch):
    """The old `except (MediaError, HTTPException, RuntimeError, httpx.HTTPError, ValueError)`
    left anything else — a TypeError in the media path, say — to kill the task silently: the
    job stayed `running` for ever and its caller polled a status that could never change."""

    async def explode(body, tmp):
        raise TypeError("'NoneType' object is not subscriptable")

    monkeypatch.setattr(adapter, "_plan_chunks", explode)
    jid = "job-typeerror"
    adapter._jobs[jid] = {"id": jid, "status": "queued", "created": time.time(),
                          "result": None, "error": None}
    asyncio.run(adapter._run_job(jid, {"model": adapter.SERVED_NAME, "messages": []}))
    job = adapter._jobs[jid]
    assert job["status"] == "error", f"the job is {job['status']!r} after an unexpected exception"
    assert job["error"]["type"] == "TypeError", job["error"]
    assert "not subscriptable" in job["error"]["detail"], job["error"]
    assert job["finished"] > 0, "a failed job must carry a finish time or it never expires"


# ---------------------------------------------------------------- 4. idle unloader


def _make_idle(monkeypatch, idle_s=1.0):
    monkeypatch.setattr(adapter, "ENGINE_IDLE_UNLOAD_S", idle_s)
    adapter._jobs.clear()
    adapter._state.update(inflight=0, queued=0, unloads=0, last_request=time.time() - 3600)


def test_idle_unloader_skips_when_a_request_arrives_during_the_probe(monkeypatch):
    """`_engine_health` awaits (two attempts, 5 s each). The decision to unload was taken before
    it and acted on after it, so a request that arrived in between had 16 GB of weights pulled
    out from under it — and the engine reloaded them, cold, mid-request."""
    _make_idle(monkeypatch)
    posts = []

    async def probe():
        adapter._state["last_request"] = time.time()   # traffic lands while the probe is in flight
        return {"loaded_model": "/models/Qwen3.6-27B-4bit"}

    async def fake_post(url, **kw):
        posts.append(url)
        return _Response(200)

    monkeypatch.setattr(adapter, "_engine_health", probe)
    monkeypatch.setattr(adapter._client, "post", fake_post)
    assert asyncio.run(adapter._idle_unload_once()) is False
    assert posts == [], "the engine was unloaded under a request that had just arrived"
    assert adapter._state["unloads"] == 0
    assert not adapter._unloading.is_set()


def test_idle_unloader_counts_only_a_2xx_unload(monkeypatch):
    """`unloads` was incremented on the POST returning at all, so a 4xx/5xx from the engine was
    reported on /health as a successful unload — the one counter that says whether the cold
    standby is actually cold."""
    _make_idle(monkeypatch)

    async def probe():
        return {"loaded_model": "/models/Qwen3.6-27B-4bit"}

    monkeypatch.setattr(adapter, "_engine_health", probe)

    async def ok(url, **kw):
        return _Response(200, b'{"unloaded": true}')

    monkeypatch.setattr(adapter._client, "post", ok)
    assert asyncio.run(adapter._idle_unload_once()) is True
    assert adapter._state["unloads"] == 1
    assert not adapter._unloading.is_set(), "the unload flag was left set: every request would stall"

    async def refused(url, **kw):
        return _Response(503, b'{"error": "busy"}')

    monkeypatch.setattr(adapter._client, "post", refused)
    adapter._state["last_request"] = time.time() - 3600
    assert asyncio.run(adapter._idle_unload_once()) is False
    assert adapter._state["unloads"] == 1, "a refused unload was counted as an unload"
    assert not adapter._unloading.is_set()


def test_acquire_waits_while_an_unload_is_in_flight():
    """The other half of the race: a request that arrives *during* the unload POST must wait for
    it rather than reach an engine whose weights are going away."""
    async def scenario():
        adapter._unloading.set()
        task = asyncio.create_task(adapter._acquire())
        await asyncio.sleep(0.15)
        got_in_early = task.done()
        adapter._unloading.clear()
        await asyncio.wait_for(task, timeout=5)
        return got_in_early

    assert asyncio.run(scenario()) is False, "a permit was handed out while the engine was unloading"
    adapter._release()
    assert _permits_all_free()


# ---------------------------------------------------------------- 5. bad base64


def test_bad_base64_data_uri_is_a_media_error():
    """`base64.b64decode` on a truncated attachment raises binascii.Error, which nothing caught:
    HTTP 500 and a traceback in adapter.log for what is plainly a bad request."""
    with pytest.raises(adapter.MediaError) as excinfo:
        asyncio.run(adapter._fetch_to_file("data:audio/wav;base64,AAAAA", "audio", []))
    assert "bad base64" in str(excinfo.value), excinfo.value


# ---------------------------------------------------------------- 6. per-segment failure


def _segment_files(tmp_path, n, seconds=300.0):
    pieces = []
    for i in range(n):
        p = tmp_path / f"seg{i}.wav"
        p.write_bytes(b"RIFF----WAVEfake")
        pieces.append((i * seconds, (i + 1) * seconds, p))
    return pieces


def _chunk_body(mode="concat"):
    return {"model": adapter.SERVED_NAME, "chunking": mode, "max_tokens": 256,
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}},
                {"type": "text", "text": "Transcribe this audio."}]}]}


def _ok_response(i, finish="stop"):
    return {"choices": [{"message": {"content": f"answer {i}"}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def test_one_failed_segment_leaves_a_marked_hole(monkeypatch, tmp_path):
    """A single engine 500 on segment 2 of 3 used to abort the whole recording and throw away
    the two answers already paid for — minutes of prefill, for nothing."""
    pieces = _segment_files(tmp_path, 3)
    monkeypatch.setattr(adapter, "_split_wav", lambda path, tmp: pieces)
    calls = []

    async def engine(body):
        i = len(calls)
        calls.append(body)
        if i == 1:
            raise adapter.HTTPException(500, "engine: ValueError in the audio encoder")
        return _ok_response(i)

    monkeypatch.setattr(adapter, "_engine_complete", engine)
    result = asyncio.run(adapter._complete_chunked(
        _chunk_body(), [(0, 0, "audio", tmp_path / "whole.wav", 900.0)], []))

    info = result["chunking"]
    assert info["segments_failed"] == 1, info
    assert [bool(s["error"]) for s in info["segments"]] == [False, True, False]
    assert "ValueError in the audio encoder" in info["segments"][1]["error"]
    assert info["segments"][0]["finish_reason"] == "stop"
    assert info["segments"][1]["finish_reason"] is None
    text = result["choices"][0]["message"]["content"]
    assert "answer 0" in text and "answer 2" in text, text
    assert "segment 2 of 3" in text and "failed:" in text, text
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["completion_tokens"] == 10, "usage must count the segments that answered"


def test_a_truncated_segment_makes_the_whole_answer_length(monkeypatch, tmp_path):
    """finish_reason is the caller's only signal that the answer was cut off at max_tokens;
    it used to be whatever the last segment happened to say."""
    pieces = _segment_files(tmp_path, 3)
    monkeypatch.setattr(adapter, "_split_wav", lambda path, tmp: pieces)
    calls = []

    async def engine(body):
        i = len(calls)
        calls.append(body)
        return _ok_response(i, finish="length" if i == 0 else "stop")

    monkeypatch.setattr(adapter, "_engine_complete", engine)
    result = asyncio.run(adapter._complete_chunked(
        _chunk_body(), [(0, 0, "audio", tmp_path / "whole.wav", 900.0)], []))
    assert result["choices"][0]["finish_reason"] == "length"
    assert result["chunking"]["segments_failed"] == 0
    assert [s["finish_reason"] for s in result["chunking"]["segments"]] == ["length", "stop", "stop"]


def test_every_segment_failing_still_raises(monkeypatch, tmp_path):
    """A partial result is better than no result; no result at all is still an error."""
    pieces = _segment_files(tmp_path, 2)
    monkeypatch.setattr(adapter, "_split_wav", lambda path, tmp: pieces)

    async def engine(body):
        raise adapter.HTTPException(502, "engine error: connection refused")

    monkeypatch.setattr(adapter, "_engine_complete", engine)
    with pytest.raises(adapter.HTTPException) as excinfo:
        asyncio.run(adapter._complete_chunked(
            _chunk_body(), [(0, 0, "audio", tmp_path / "whole.wav", 600.0)], []))
    assert excinfo.value.status_code == 502


def test_chunked_segments_keep_the_idle_unloader_away(monkeypatch, tmp_path):
    """A chunked request is minutes of engine calls that never pass through `_acquire`; on the
    replica instance the unloader could decide the box was idle and unload mid-recording."""
    pieces = _segment_files(tmp_path, 2)
    monkeypatch.setattr(adapter, "_split_wav", lambda path, tmp: pieces)
    seen = []

    async def engine(body):
        seen.append(adapter._state["last_request"])
        return _ok_response(len(seen))

    monkeypatch.setattr(adapter, "_engine_complete", engine)
    adapter._state["last_request"] = 0.0
    asyncio.run(adapter._complete_chunked(
        _chunk_body(), [(0, 0, "audio", tmp_path / "whole.wav", 600.0)], []))
    assert adapter._state["last_request"] > time.time() - 60, (
        "last_request was not touched while the segments ran")


# ---------------------------------------------------------------- 9. degenerate tails


def _fake_cut(path, start, end, dst):
    dst.write_bytes(b"fake-segment")
    return True


@pytest.mark.parametrize("seconds,expected", [
    (121.0, [(0, 121)]),                        # 1 s tail: absorbed, not its own engine call
    (128.0, [(0, 128)]),                        # 8 s tail: absorbed
    (140.0, [(0, 120), (120, 140)]),            # 20 s tail: worth a segment of its own
    (300.0, [(0, 120), (120, 240), (240, 300)]),
])
def test_degenerate_video_tail_is_absorbed(monkeypatch, tmp_path, seconds, expected):
    monkeypatch.setattr(adapter, "MEDIA_TMP", tmp_path)
    monkeypatch.setattr(adapter, "_cut_video_opencv", _fake_cut)
    segments = adapter._split_video(tmp_path / "no-such-clip.mp4", seconds, [])
    assert [(round(s), round(e)) for s, e, _ in segments] == expected


def test_audio_split_never_leaves_a_scrap(monkeypatch, tmp_path):
    """The quiet point can legitimately fall at the very chunk limit. On a 305 s recording whose
    only silence is at 299.9 s the old search put the cut there and emitted a 5 s piece: a whole
    engine call, a header in the stitched answer, and nothing in it."""
    rate, seconds = 16000, 305
    x = np.full(rate * seconds, 8000, dtype="<i2")
    quiet = int(299.9 * rate)
    x[quiet:quiet + int(0.05 * rate)] = 0
    src = tmp_path / "loud.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(x.tobytes())
    monkeypatch.setattr(adapter, "MEDIA_TMP", tmp_path)

    pieces = adapter._split_wav(src, [])
    lengths = [e - s for s, e, _ in pieces]
    assert min(lengths) >= adapter.VIDEO_MIN_SEGMENT_SECONDS, (
        f"a {min(lengths):.1f}s scrap got its own engine call: {[round(v, 1) for v in lengths]}")
    assert max(lengths) <= adapter.AUDIO_CHUNK_SECONDS + 0.01, [round(v, 1) for v in lengths]
    assert abs(sum(lengths) - seconds) < 0.01, "the pieces no longer add up to the recording"
    assert all(abs(pieces[i][1] - pieces[i + 1][0]) < 1e-6 for i in range(len(pieces) - 1))


# ---------------------------------------------------------------- 10. job admission


def test_job_queue_admission_refuses_over_the_cap(monkeypatch):
    """/v1/jobs took every submission: each job is a task holding its media on disk and waiting
    on the same MAX_INFLIGHT permits, so a client that polls nothing could fill the disk and the
    job table with work that would not start for hours."""
    ran = []

    async def fake_run(jid, body):
        ran.append(jid)

    monkeypatch.setattr(adapter, "_run_job", fake_run)
    adapter._jobs.clear()
    for i in range(adapter.MAX_QUEUE - 1):
        adapter._jobs[f"stub{i}"] = {"id": f"stub{i}", "status": "running", "created": time.time(),
                                     "result": None, "error": None}
    body = {"model": adapter.SERVED_NAME, "messages": [{"role": "user", "content": "x"}]}

    async def submit():
        out = await adapter.submit_job(_Req(body))
        await asyncio.sleep(0)   # let the task start, so nothing is left pending
        return out

    accepted = asyncio.run(submit())          # the 16th
    assert accepted["status"] == "queued" and len(ran) == 1
    assert sum(1 for j in adapter._jobs.values() if j["status"] in ("queued", "running")) == adapter.MAX_QUEUE

    with pytest.raises(adapter.HTTPException) as excinfo:   # the 17th
        asyncio.run(adapter.submit_job(_Req(body)))
    assert excinfo.value.status_code == 503, excinfo.value.detail
    assert "queue full" in str(excinfo.value.detail)
    assert len(ran) == 1, "a refused submission still started a job"


# ---------------------------------------------------------------- 11. SSE keepalives


_CHUNKED_RESULT = {
    "id": "chatcmpl-test", "created": 1, "model": adapter.SERVED_NAME,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "the stitched answer"},
                 "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    "chunking": {"mode": "concat", "segments_failed": 0},
}


def _collect_stream():
    async def run():
        return [frame async for frame in adapter._chunked_stream({}, [("part",)], [])]
    return asyncio.run(run())


def test_chunked_stream_emits_keepalives_while_the_segments_run(monkeypatch):
    """A chunked request cannot stream anything until every segment is stitched, which is
    minutes. Cloudflare drops an idle tunnel connection at 100 s, so the caller saw the request
    die rather than the answer."""
    monkeypatch.setattr(adapter, "SSE_KEEPALIVE_S", 0.05)

    async def slow(body, long_parts, tmp, progress=None):
        await asyncio.sleep(0.3)
        return _CHUNKED_RESULT

    monkeypatch.setattr(adapter, "_complete_chunked", slow)
    frames = _collect_stream()
    assert frames.count(": keepalive\n\n") >= 3, frames
    assert frames[-1].strip() == "data: [DONE]", frames[-3:]
    assert "the stitched answer" in frames[-3], frames[-3:]


def test_chunked_stream_reports_a_failure_in_band(monkeypatch):
    """The 200 and the SSE headers are already on the wire when the segments fail, so the error
    has to arrive as a frame — not as a broken connection."""
    monkeypatch.setattr(adapter, "SSE_KEEPALIVE_S", 0.05)

    async def boom(body, long_parts, tmp, progress=None):
        raise adapter.HTTPException(400, "chunking handles one long audio or video part per request")

    monkeypatch.setattr(adapter, "_complete_chunked", boom)
    frames = _collect_stream()
    assert frames[-1].strip() == "data: [DONE]"
    payload = json.loads(frames[-2][len("data: "):])
    assert payload["error"]["code"] == 400
    assert "one long audio or video part" in payload["error"]["message"]


# ---------------------------------------------------------------- live service
#
# Everything above runs against the module. This one needs the *running* adapter to carry these
# fixes, which it does not until the daemons are restarted — so it skips with that reason rather
# than reporting a fix the serving process has never seen.


@pytest.mark.skipif(not adapter_running_current_code(), reason=ADAPTER_OLD_CODE_REASON)
def test_live_adapter_rejects_bad_base64_with_400(omni):
    status, body = http_status(f"{OMNI_URL}/v1/chat/completions", {
        "model": "omni", "max_tokens": 8, "chunking": "off",
        "messages": [{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,AAAAA"}},
            {"type": "text", "text": "Transcribe this."}]}]}, timeout=60)
    assert status == 400, f"expected 400, got {status}: {str(body)[:300]}"
    assert "bad base64" in json.dumps(body), body

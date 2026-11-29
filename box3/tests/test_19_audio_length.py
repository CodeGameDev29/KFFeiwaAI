"""

Box 2 reported an MP3 attachment coming back from `omni` as 2,048 x "<unk>" with HTTP 200. It is
not the MP3, the converter or the WAV container: it is the number of 16 kHz samples. mlx-vlm
0.6.17's Nemotron omni feature extractor builds 1 + n//160 mel frames and marks only n//160
valid, so the last mel frame is always masked; after the 8x subsampling that becomes a masked
ENCODER frame exactly when (n // 160) % 8 == 0, and when the encoder frame count is then a
multiple of 16 the encoder output is poisoned and the LLM emits "<unk>" to max_tokens. Measured
on the live engine: floods at k = n//160 = 120, 248, 376, ... i.e. k % 128 == 120.

Two defences, both tested here:
  1. `_safe_audio_length` pads any clip whose length would leave a masked encoder frame, so the
     precondition of the fault is removed for every clip this adapter sends — and for the rule
     to hold, every clip now leaves the adapter as 16 kHz mono 16-bit PCM.
  2. the <unk>-flood guard refuses to return an answer that is only unknown-token markup: one
     retry at a different clip length, then HTTP 502.

Everything above the live section drives `box3/adapter/main.py` in-process, so it proves the NEW
code without the live adapter, which keeps running the version it was last kickstarted on. The
live tests skip with that reason until `ai.feiwa.box3.omni` is restarted (sudo).
"""
import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import pytest

from conftest import (
    ADAPTER_OLD_CODE_REASON, MEDIA_DIR, OMNI_URL, REPO_ROOT, adapter_running_current_code,
    completion_text, http_status, make_audio_fixture, record_measurement, sh,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test

# Box 2's committed fixture: 3.76 s of synthesised speech, "A red fox crosses the frozen river
# at dawn.", mono 22 kHz MP3. It is used rather than a clip made here because CoreAudio cannot
# ENCODE mp3 — `afconvert` on this Mac reads MP3 and writes WAV/AAC/ALAC, so a local MP3 fixture
# is not producible. At 16 kHz it is 60,186 samples: k = 376, the failing class.
FIXTURE_MP3 = REPO_ROOT / "box3/tests/fixtures/speech_fox_river_3s.mp3"
FIXTURE_SAMPLES_16K = 60186
FLOOD_K_376 = 60186        # k = 376 -> encoder frames 48 -> flood
FLOOD_K_120 = 19280        # k = 120 -> encoder frames 16 -> flood (the first one measured)


# ---------------------------------------------------------------- helpers


def _wav_bytes(n_samples, rate=16000, channels=1, width=2, value=b"\x01\x00"):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(value * (n_samples * channels * (width // 2)))
    return buf.getvalue()


def _frames(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes()


def _audio_part_bytes(wav_bytes):
    return {"type": "input_audio",
            "input_audio": {"data": base64.b64encode(wav_bytes).decode(), "format": "wav"}}


def _body(wav_bytes=None, stream=False, text="What is said in this audio?"):
    content = [{"type": "text", "text": text}]
    if wav_bytes is not None:
        content.insert(0, _audio_part_bytes(wav_bytes))
    return {"model": adapter.SERVED_NAME, "max_tokens": 32, "stream": stream, "chunking": "off",
            "messages": [{"role": "user", "content": content}]}


class _Req:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


class _StreamResponse:
    """Enough of a streamed httpx.Response for `chat_completions`."""

    def __init__(self, deltas, status_code=200):
        self.status_code = status_code
        self._deltas = list(deltas)
        self.closed = 0

    async def aiter_lines(self):
        head = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "engine"}
        for d in self._deltas:
            yield "data: " + json.dumps({**head, "choices": [
                {"index": 0, "delta": {"content": d}, "finish_reason": None}]})
            yield ""
        yield "data: " + json.dumps({**head, "choices": [
            {"index": 0, "delta": {}, "finish_reason": "stop"}]})
        yield ""
        yield "data: [DONE]"
        yield ""

    async def aread(self):
        return b""

    async def aclose(self):
        self.closed += 1


def _engine_audio_samples(engine_body):
    """The 16 kHz sample count of every clip in a body as it left for the engine."""
    out = []
    for m in engine_body.get("messages", []):
        for part in (m.get("content") if isinstance(m.get("content"), list) else []) or []:
            if isinstance(part, dict) and part.get("type") == "input_audio":
                out.append(_frames(base64.b64decode(part["input_audio"]["data"])))
    return out


def _flood(n=2048):
    return {"id": "chatcmpl-f", "created": 1, "model": "engine",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "<unk>" * n},
                         "finish_reason": "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": n, "total_tokens": n + 10}}


def _answer(text="A red fox crosses the frozen river at dawn."):
    return {"id": "chatcmpl-a", "created": 1, "model": "engine",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 9, "total_tokens": 19}}


@pytest.fixture(autouse=True)
def isolate_adapter_state():
    """`main` is imported once per session (test_17, test_18 and test_45 use it too)."""
    state, jobs = dict(adapter._state), dict(adapter._jobs)
    yield
    adapter._state.clear(); adapter._state.update(state)
    adapter._jobs.clear(); adapter._jobs.update(jobs)
    adapter._unloading.clear()
    if adapter._sem._value != adapter.MAX_INFLIGHT:
        adapter._sem = asyncio.Semaphore(adapter.MAX_INFLIGHT)


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setitem(adapter._state, "engine_model", "/fake/model")


# ---------------------------------------------------------------- 1. the length rule


def test_pads_exactly_when_the_last_encoder_frame_would_be_masked():
    """The rule, swept across a whole 400-sample band including both failing classes' edges:
    pad iff (n // 160) % 8 == 0, by exactly one mel frame, and never leave a masked length."""
    padded = []
    for n in range(19100, 19500):
        out = adapter._safe_audio_length(_wav_bytes(n))
        want = n + (160 if (n // 160) % 8 == 0 else 0)
        assert _frames(out) == want, f"n={n} (k={n // 160}) -> {_frames(out)}, expected {want}"
        assert not adapter._mel_frame_masked(_frames(out)), f"n={n} still ends in a masked frame"
        if _frames(out) != n:
            padded.append(n)
    assert padded == list(range(19200, 19360)), "the padded band is not the 160 samples of k=120"


def test_an_unmasked_clip_is_returned_byte_for_byte():
    """Padding a clip that does not need it would change every clip's length for nothing."""
    raw = _wav_bytes(12345)             # k = 77
    assert adapter._safe_audio_length(raw) is raw or adapter._safe_audio_length(raw) == raw


def test_padding_is_idempotent():
    """Padding moves n//160 by exactly one, so the rule can never fire twice on the same clip —
    which matters because a clip passes `_normalize_part` once per engine call (and a chunked
    recording makes one call per segment)."""
    once = adapter._safe_audio_length(_wav_bytes(FLOOD_K_376))
    twice = adapter._safe_audio_length(once)
    assert _frames(once) == FLOOD_K_376 + 160
    assert twice == once, "a second pass padded the clip again"


def test_the_padded_wav_is_a_valid_wav_of_the_original_audio_plus_silence():
    """The header has to survive: the engine reads this with `wave`/miniaudio, and a clip that
    decodes to nothing is a worse failure than the one being fixed."""
    n = FLOOD_K_120
    out = adapter._safe_audio_length(_wav_bytes(n))
    with wave.open(io.BytesIO(out)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        assert w.getcomptype() == "NONE"
        assert w.getnframes() == n + 160
        frames = w.readframes(w.getnframes())
    assert len(frames) == (n + 160) * 2
    assert frames[: n * 2] == b"\x01\x00" * n, "the original audio was altered"
    assert frames[n * 2:] == b"\x00\x00" * 160, "the pad is not silence"


def test_the_retry_lever_lands_on_a_different_and_still_safe_length():
    """The <unk>-flood retry has to reach the engine at a length that differs from the first
    attempt's — otherwise the retry is the same failing request — and must itself be outside the
    masked class, which a naive +160 would not guarantee (k = 7 becomes k = 8)."""
    for n in (FLOOD_K_376, 160 * 7 + 5, 12345):
        first = _frames(adapter._safe_audio_length(_wav_bytes(n)))
        retry = _frames(adapter._safe_audio_length(_wav_bytes(n), adapter.AUDIO_PAD_SAMPLES))
        assert retry != first, f"n={n}: the retry would send the same {retry} samples again"
        assert not adapter._mel_frame_masked(retry), f"n={n}: the retry lands on a masked length"


def test_it_refuses_a_clip_that_is_not_16k_mono_pcm():
    """The rule is stated in the 16 kHz domain. Applying it to a 44.1 kHz clip would pad the
    wrong number of samples and prove nothing, so it is an internal error, not a silent pass."""
    with pytest.raises(adapter.MediaError) as excinfo:
        adapter._safe_audio_length(_wav_bytes(1000, rate=44100, channels=2))
    assert "16 kHz mono" in str(excinfo.value)


def test_box2_fixture_converts_to_the_failing_length():
    """The measurement this whole fix rests on: Box 2's committed MP3 is 60,186 samples at
    16 kHz — k = 376, k % 128 == 120 — and the rule moves it to 60,346."""
    if not FIXTURE_MP3.is_file():
        pytest.skip(f"Box 2's fixture is not shipped in the export: {FIXTURE_MP3}")
    if shutil.which("afconvert") is None:
        pytest.skip("afconvert is macOS-only; the pinned sample count was measured on a Mac")
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    wav = MEDIA_DIR / "fox_river_16k.wav"
    sh("afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(FIXTURE_MP3), str(wav))
    raw = wav.read_bytes()
    assert _frames(raw) == FIXTURE_SAMPLES_16K, f"the fixture is now {_frames(raw)} samples"
    assert (FIXTURE_SAMPLES_16K // 160) % 8 == 0 and (FIXTURE_SAMPLES_16K // 160) % 128 == 120
    assert _frames(adapter._safe_audio_length(raw)) == FIXTURE_SAMPLES_16K + 160
    record_measurement("audio_unk_flood_fixture_samples_16k", FIXTURE_SAMPLES_16K)
    record_measurement("audio_unk_flood_fixture_padded_samples_16k", FIXTURE_SAMPLES_16K + 160)


# ---------------------------------------------------------------- 2. every clip is 16 kHz mono


def test_a_44k_stereo_pcm_wav_no_longer_passes_through_unconverted(fake_model):
    if shutil.which("afconvert") is None:
        pytest.skip("afconvert is macOS-only; the clip under test (44.1 kHz stereo) needs it")
    src = _wav_bytes(22050, rate=44100, channels=2)     # 0.5 s, 44.1 kHz stereo
    tmp = []
    try:
        prep = adapter.AudioPrep()
        part = asyncio.run(adapter._normalize_part(_audio_part_bytes(src), tmp, prep))
        sent = base64.b64decode(part["input_audio"]["data"])
    finally:
        adapter._cleanup(tmp)
    with wave.open(io.BytesIO(sent)) as w:
        rate, channels, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
    assert (rate, channels, width) == (16000, 1, 2), f"the engine was sent {rate} Hz, {channels} ch"
    assert abs(n / 16000 - 0.5) < 0.02, f"{n} samples is not the half second that went in"
    assert not adapter._mel_frame_masked(n), "the converted clip ends in a masked encoder frame"
    assert prep.sample_counts == [n], prep.sample_counts


def test_an_input_audio_wav_is_padded_on_its_way_to_the_engine(fake_model):
    """The choke point: every audio clip reaches the engine through `_normalize_part`, including
    the ones a chunked recording hands over segment by segment."""
    tmp = []
    try:
        prep = adapter.AudioPrep()
        part = asyncio.run(adapter._normalize_part(
            _audio_part_bytes(_wav_bytes(FLOOD_K_376)), tmp, prep))
    finally:
        adapter._cleanup(tmp)
    sent = _frames(base64.b64decode(part["input_audio"]["data"]))
    assert sent == FLOOD_K_376 + 160, sent
    assert prep.sample_counts == [sent]


def test_a_split_segment_is_padded_too(fake_model):
    """`_split_wav` cuts on quiet points, so a segment lands on whatever length the speech
    gives it — each segment is a separate engine call and needs the rule of its own."""
    if os.name == "nt":
        pytest.skip("the file-URL branch of the adapter is POSIX (measured on Mac/Linux; the segment path is not shipped here)")
    tmp = []
    try:
        piece = adapter.MEDIA_TMP / "seg-k376.wav"
        piece.write_bytes(_wav_bytes(FLOOD_K_376))
        tmp.append(piece)
        prep = adapter.AudioPrep()
        part = asyncio.run(adapter._normalize_part(
            {"type": "audio_url", "audio_url": {"url": piece.resolve().as_uri()}}, tmp, prep))
    finally:
        adapter._cleanup(tmp)
    assert _frames(base64.b64decode(part["input_audio"]["data"])) == FLOOD_K_376 + 160


# ---------------------------------------------------------------- 3. the <unk>-flood guard


@pytest.mark.parametrize("content,expected", [
    ("<unk>" * 2048, True),
    ("<unk> " * 2048, True),
    ("A red fox crosses the frozen river at dawn.", False),
    ("The tokenizer printed <unk> once, in the middle of this sentence.", False),
    ("", False),
    ("   ", False),
    (None, False),
])
def test_unk_flood_detector(content, expected):
    assert adapter._is_unk_flood(content) is expected


def test_a_flood_is_retried_once_at_a_different_length_and_then_502(monkeypatch, fake_model):
    """Two floods in a row is a 502 naming the clip — never a 200 carrying the markup."""
    seen = []

    async def fake_post(engine_body):
        seen.append(_engine_audio_samples(engine_body))
        return 200, _flood()

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    with pytest.raises(adapter.HTTPException) as excinfo:
        asyncio.run(adapter.chat_completions(_Req(_body(_wav_bytes(FLOOD_K_376)))))
    assert excinfo.value.status_code == 502, excinfo.value.detail
    detail = excinfo.value.detail
    assert "no usable output" in detail["message"], detail
    assert str(FLOOD_K_376 + 160) in detail["message"], "the 502 does not name the clip's length"
    assert detail["audio_samples_16k"] == [FLOOD_K_376 + 160]
    assert len(seen) == 2, f"the request was tried {len(seen)} times, expected exactly two"
    assert seen[0] != seen[1], f"the retry sent the same clip length twice: {seen}"
    assert adapter._state["unk_floods"] == 1
    assert adapter._state["unk_flood_retries_ok"] == 0
    assert adapter._state["inflight"] == 0 and adapter._sem._value == adapter.MAX_INFLIGHT


def test_a_flood_that_clears_on_the_retry_is_answered_normally(monkeypatch, fake_model):
    """The whole point of the retry: a clip length nobody has mapped yet still gets an answer."""
    seen = []

    async def fake_post(engine_body):
        seen.append(_engine_audio_samples(engine_body))
        return (200, _flood()) if len(seen) == 1 else (200, _answer())

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    out = asyncio.run(adapter.chat_completions(_Req(_body(_wav_bytes(FLOOD_K_376)))))
    assert out.status_code == 200
    payload = json.loads(bytes(out.body))
    assert "fox" in payload["choices"][0]["message"]["content"]
    assert payload["model"] == adapter.SERVED_NAME
    assert seen == [[FLOOD_K_376 + 160], [FLOOD_K_376 + 320]], seen
    assert adapter._state["unk_floods"] == 1 and adapter._state["unk_flood_retries_ok"] == 1


def test_a_text_only_flood_is_not_retried_but_is_still_refused(monkeypatch, fake_model):
    """Nothing to re-cut, so the retry is pointless — but the markup is still not an answer."""
    calls = []

    async def fake_post(engine_body):
        calls.append(engine_body)
        return 200, _flood()

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    with pytest.raises(adapter.HTTPException) as excinfo:
        asyncio.run(adapter.chat_completions(_Req(_body(None))))
    assert excinfo.value.status_code == 502
    assert excinfo.value.detail["audio_samples_16k"] == []
    assert len(calls) == 1, "a request with no audio was retried at the same length"


def test_a_normal_answer_is_never_touched(monkeypatch, fake_model):
    """The guard must be invisible to every request that works."""
    calls = []

    async def fake_post(engine_body):
        calls.append(engine_body)
        return 200, _answer()

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    out = asyncio.run(adapter.chat_completions(_Req(_body(_wav_bytes(FLOOD_K_376)))))
    assert out.status_code == 200 and len(calls) == 1
    assert adapter._state["unk_floods"] == 0
    assert "fox" in json.loads(bytes(out.body))["choices"][0]["message"]["content"]


def test_a_job_fails_instead_of_storing_the_markup(monkeypatch, fake_model):
    """/v1/jobs is polled, not streamed, so it gets the full guard. A job whose `result` is
    2,048 "<unk>" is a job that will be shown to somebody as an answer."""
    async def fake_post(engine_body):
        return 200, _flood()

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    jid = "job-unk"
    adapter._jobs[jid] = {"id": jid, "status": "queued", "created": time.time(),
                          "result": None, "error": None}
    asyncio.run(adapter._run_job(jid, _body(_wav_bytes(FLOOD_K_376))))
    job = adapter._jobs[jid]
    assert job["status"] == "error", job
    assert job["result"] is None
    assert "no usable output" in json.dumps(job["error"]), job["error"]
    assert adapter._state["inflight"] == 0 and adapter._sem._value == adapter.MAX_INFLIGHT


def test_a_chunk_segment_that_floods_twice_becomes_a_marked_hole(monkeypatch, fake_model):
    """`_engine_complete` carries the guard, so a poisoned segment of a long recording is a
    named gap in the stitched answer instead of markup pasted into it."""
    async def fake_post(engine_body):
        return 200, _flood()

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    with pytest.raises(adapter.HTTPException) as excinfo:
        asyncio.run(adapter._engine_complete(_body(_wav_bytes(FLOOD_K_376))))
    assert excinfo.value.status_code == 502
    assert adapter._state["inflight"] == 0 and adapter._sem._value == adapter.MAX_INFLIGHT


# ---------------------------------------------------------------- 4. the streamed path


def _collect(body, monkeypatch, deltas):
    resp = _StreamResponse(deltas)

    async def fake_send(req, **kw):
        return resp

    monkeypatch.setattr(adapter._client, "send", fake_send)

    async def run():
        out = await adapter.chat_completions(_Req(body))
        return [f async for f in out.body_iterator], resp

    return asyncio.run(run())


def test_a_streamed_answer_is_passed_through_unchanged(monkeypatch, fake_model):
    """The flood guard holds back only the first UNK_STREAM_PROBE_CHARS of text; a normal
    answer must come out whole, in order, and renamed to `omni`."""
    frames, resp = _collect(_body(_wav_bytes(FLOOD_K_376), stream=True), monkeypatch,
                            ["A red fox ", "crosses the frozen ", "river at dawn."])
    text = "".join(adapter._delta_text(json.loads(f[len("data: "):]))
                   for f in frames if f.startswith("data: ") and "[DONE]" not in f)
    assert text == "A red fox crosses the frozen river at dawn."
    assert [f for f in frames if f.strip()][-1].strip() == "data: [DONE]", frames[-3:]
    assert all('"model": "omni"' in f or "[DONE]" in f or not f.strip() for f in frames)
    assert adapter._state["unk_floods"] == 0
    assert adapter._state["inflight"] == 0 and adapter._sem._value == adapter.MAX_INFLIGHT


def test_a_short_streamed_answer_still_reaches_the_client(monkeypatch, fake_model):
    """An answer shorter than the probe window ends before the guard has decided anything, so
    the held-back prefix has to be flushed when the stream ends — not dropped."""
    frames, _ = _collect(_body(_wav_bytes(1000), stream=True), monkeypatch, ["Yes."])
    assert any('"content": "Yes."' in f for f in frames), frames


def test_a_streamed_flood_is_replaced_by_the_padded_retry(monkeypatch, fake_model):
    """Nothing has reached the client while the probe is held, so the answer can still be
    fixed: the flood is dropped, the request re-run at a different clip length, and the real
    answer replayed as one delta."""
    async def fake_post(engine_body):
        return 200, _answer()

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    frames, resp = _collect(_body(_wav_bytes(FLOOD_K_376), stream=True), monkeypatch,
                            ["<unk>"] * 40)
    body = "".join(frames)
    assert "<unk>" not in body, f"the flood reached the client: {body[:200]}"
    assert "A red fox crosses the frozen river at dawn." in body
    assert frames[-1].strip() == "data: [DONE]"
    assert resp.closed, "the engine was left generating markup nobody would read"
    assert adapter._state["unk_floods"] == 1 and adapter._state["unk_flood_retries_ok"] == 1
    assert adapter._state["inflight"] == 0 and adapter._sem._value == adapter.MAX_INFLIGHT


def test_a_streamed_flood_that_survives_the_retry_is_an_in_band_error(monkeypatch, fake_model):
    """The 200 and its headers left long ago, so there is no 502 left to send — but the markup
    is still not delivered as an answer."""
    async def fake_post(engine_body):
        return 200, _flood()

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    frames, _ = _collect(_body(_wav_bytes(FLOOD_K_376), stream=True), monkeypatch, ["<unk>"] * 40)
    assert frames[-1].strip() == "data: [DONE]"
    payload = json.loads(frames[-2][len("data: "):])
    assert payload["error"]["code"] == 502
    assert "no usable output" in payload["error"]["message"]
    assert payload["error"]["audio_samples_16k"] == [FLOOD_K_376 + 160]
    assert "<unk>" not in "".join(frames[:-2]), "flood text was emitted before the error"


def test_health_reports_the_flood_counters(monkeypatch):
    async def no_engine():
        return None

    monkeypatch.setattr(adapter, "_engine_health", no_engine)
    adapter._state["unk_floods"] = 3
    adapter._state["unk_flood_retries_ok"] = 2
    out = asyncio.run(adapter.health())
    assert out["unk_floods"] == 3 and out["unk_flood_retries_ok"] == 2


# ---------------------------------------------------------------- 5. live service
#
# Everything above runs against the module. These need the *running* adapter to carry the fix,
# which it does not until `ai.feiwa.box3.omni` is restarted (sudo) — so they skip with that
# reason rather than reporting a fix the process serving :8001 has never seen.

LIVE = pytest.mark.skipif(not adapter_running_current_code(), reason=ADAPTER_OLD_CODE_REASON)


def _exact_length_clip(n_samples, name):
    """The spoken fixture, truncated or zero-padded to exactly `n_samples` at 16 kHz."""
    src = make_audio_fixture()
    with wave.open(str(src)) as r:
        assert (r.getframerate(), r.getnchannels(), r.getsampwidth()) == (16000, 1, 2)
        frames = r.readframes(r.getnframes())
    frames = frames[: n_samples * 2].ljust(n_samples * 2, b"\x00")
    out = MEDIA_DIR / name
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(frames)
    return out


def _ask(part, max_tokens=60, timeout=180):
    status, body = http_status(f"{OMNI_URL}/v1/chat/completions", {
        "model": "omni", "max_tokens": max_tokens, "temperature": 0.0, "chunking": "off",
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            part, {"type": "text", "text": "What is said in this audio? Answer with the words only."}]}],
    }, timeout=timeout)
    assert status == 200, f"HTTP {status}: {str(body)[:400]}"
    return completion_text(body)


@LIVE
@pytest.mark.usefixtures("replica_must_be_cold")
def test_live_box2_mp3_fixture_is_transcribed(omni):
    if not FIXTURE_MP3.is_file():
        pytest.skip(f"Box 2's fixture is not shipped in the export: {FIXTURE_MP3}")
    b64 = base64.b64encode(FIXTURE_MP3.read_bytes()).decode()
    text = _ask({"type": "audio_url", "audio_url": {"url": f"data:audio/mpeg;base64,{b64}"}})
    assert "<unk>" not in text, f"still flooding: {text[:200]!r}"
    low = text.lower()
    assert "fox" in low and "river" in low, text
    record_measurement("audio_unk_flood_fixture_live_answer", text[:120])


@LIVE
@pytest.mark.usefixtures("replica_must_be_cold")
def test_live_clip_at_the_failing_length_k376(omni):
    """A locally built clip trimmed to exactly 60,186 samples — the failing class, from a
    different recording, so the fix is about length and not about that one MP3."""
    wav = _exact_length_clip(FLOOD_K_376, "speech_k376.wav")
    assert wav.stat().st_size == FLOOD_K_376 * 2 + 44
    text = _ask({"type": "input_audio",
                 "input_audio": {"data": base64.b64encode(wav.read_bytes()).decode(), "format": "wav"}})
    assert "<unk>" not in text, f"still flooding at {FLOOD_K_376} samples: {text[:200]!r}"
    assert sum(w.isalpha() for w in text.split()) >= 3, f"no words came back: {text!r}"
    assert "fox" in text.lower(), text


@LIVE
@pytest.mark.usefixtures("replica_must_be_cold")
def test_live_clip_at_the_failing_length_k120(omni):
    """The shortest failing length measured (1.205 s, encoder frame count 16). Too short to
    assert on a particular word, so this asserts real speech came back at all."""
    wav = _exact_length_clip(FLOOD_K_120, "speech_k120.wav")
    text = _ask({"type": "input_audio",
                 "input_audio": {"data": base64.b64encode(wav.read_bytes()).decode(), "format": "wav"}})
    assert "<unk>" not in text, f"still flooding at {FLOOD_K_120} samples: {text[:200]!r}"
    assert sum(w.strip(".,!?'\"").isalpha() for w in text.split()) >= 2, f"no words came back: {text!r}"


@LIVE
@pytest.mark.usefixtures("replica_must_be_cold")
def test_live_non_16k_wav_is_converted_and_still_clean(omni):
    """The same clip at 22,050 Hz: before this fix a PCM WAV was forwarded at whatever rate it
    arrived and the engine resampled it, so the adapter's length rule never applied to it."""
    src = _exact_length_clip(FLOOD_K_376, "speech_k376.wav")
    dst = MEDIA_DIR / "speech_k376_22k.wav"
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", "-c", "1", str(src), str(dst)],
                   check=True, capture_output=True, timeout=120)
    with wave.open(str(dst)) as w:
        assert w.getframerate() == 22050
    text = _ask({"type": "input_audio",
                 "input_audio": {"data": base64.b64encode(dst.read_bytes()).decode(), "format": "wav"}})
    assert "<unk>" not in text, f"22,050 Hz clip flooded: {text[:200]!r}"
    assert "fox" in text.lower(), text

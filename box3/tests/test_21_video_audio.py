"""

Box 2 filed it: "what is said in this video?" came back describing the picture. mlx-vlm 0.6.17
hands the model a video's frames and nothing else — `server/openai.py` builds its `audio` list
only from `input_audio` parts, and `load_video` demuxes no audio — although the model takes
audio and frames together (test_20_modalities.py::test_audio_video_combined). So the adapter
extracts the track itself (CoreAudio: `afinfo` to detect, `afconvert` to convert) and sends it as
an input_audio part beside the frames, through the SAME gate as every other clip
(`_engine_audio_part`: 16 kHz mono, the 399 s ceiling, the <unk> length rule).

Covered here: detection (has audio / silent), the parts list produced for each case, the opt-out,
the caller's own audio winning, the too-long omission, the per-segment slices a chunked video
gets, the `media` report, and the measured ingest cost of a 60 s soundtrack.

Everything above the live section drives `box3/adapter/main.py` in-process, so it proves the NEW
code without the live adapter, which keeps running the version it was last kickstarted on. The
live tests skip with that reason until `ai.feiwa.box3.omni` is restarted (sudo).
"""
import asyncio
import base64
import importlib
import io
import json
import os
import shutil
import sys
import time
import urllib.request
import wave
from pathlib import Path

import pytest

from conftest import (
    ADAPTER_OLD_CODE_REASON, BOX3_HOME, EARLY_CUE_WORD, LATE_CUE_WORD, MEDIA_DIR, OMNI_URL,
    SPEECH_VIDEO_WORDS, adapter_running_current_code, completion_text, http_json, http_status,
    make_audio_fixture, make_image_fixture, make_long_speech_video_fixture,
    make_speech_video_fixture, make_speech_timeline_wav, make_video_fixture,
    mux_audio_into_video, record_measurement, require_engine,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test

RATE = 16000


# ---------------------------------------------------------------- helpers


@pytest.fixture(scope="module")
def speech_video():
    """8 s: the picture says FEIWA, the soundtrack says "pineapple lighthouse"."""
    return make_speech_video_fixture()


@pytest.fixture(scope="module")
def silent_video():
    return make_video_fixture()


@pytest.fixture(autouse=True)
def isolate_adapter_state():
    """`main` is imported once per session (test_17, test_18, test_19 and test_45 use it too)."""
    state, jobs = dict(adapter._state), dict(adapter._jobs)
    yield
    adapter._state.clear(); adapter._state.update(state)
    adapter._jobs.clear(); adapter._jobs.update(jobs)
    adapter._unloading.clear()
    if adapter._sem._value != adapter.MAX_INFLIGHT:
        adapter._sem = asyncio.Semaphore(adapter.MAX_INFLIGHT)


@pytest.fixture(autouse=True)
def omni_instance(monkeypatch):
    """These rows are the omni instance's (soundtracks on). The in-process module resolves
    OMNI_VIDEO_AUDIO=auto from OMNI_ENGINE_MODEL, which a test run does not set (-> off);
    section 7 covers that resolution itself. A row that wants the switch off sets it again."""
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", True)


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setitem(adapter._state, "engine_model", "/fake/model")


class _Req:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


def video_part(path):
    return {"type": "video_url", "video_url": {"url": Path(path).resolve().as_uri()}}


def _wav_bytes(n_samples, value=b"\x01\x00"):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(value * n_samples)
    return buf.getvalue()


def _frames(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes()


def _body(parts, text="What is said in this video? Quote the spoken words.", **extra):
    body = {"model": adapter.SERVED_NAME, "max_tokens": 64, "temperature": 0.0, "chunking": "off",
            "messages": [{"role": "user", "content": list(parts) + [{"type": "text", "text": text}]}]}
    body.update(extra)
    return body


def _normalize(body, prep=None):
    """`_normalize_body` with its temp files cleaned up: (engine body, prep)."""
    prep = prep or adapter.AudioPrep()
    tmp = []
    try:
        return asyncio.run(adapter._normalize_body(body, tmp, prep)), prep
    finally:
        adapter._cleanup(tmp)


def _parts(engine_body, mi=-1):
    content = engine_body["messages"][mi]["content"]
    return [p.get("type") for p in content if isinstance(p, dict)]


def _audio_clips(engine_body):
    """Every input_audio part of a body, decoded to raw WAV bytes."""
    out = []
    for m in engine_body.get("messages", []):
        for p in (m.get("content") if isinstance(m.get("content"), list) else []) or []:
            if isinstance(p, dict) and p.get("type") == "input_audio":
                out.append(base64.b64decode(p["input_audio"]["data"]))
    return out


def _system_text(engine_body):
    m = engine_body["messages"][0]
    if m.get("role") != "system":
        return ""
    c = m.get("content")
    if isinstance(c, list):
        return "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def _user_texts(engine_body):
    """The text parts of the last (user) message, in order."""
    return [p["text"] for p in engine_body["messages"][-1]["content"]
            if isinstance(p, dict) and p.get("type") == "text"]


def _answer(text="Pineapple lighthouse."):
    return {"id": "chatcmpl-a", "created": 1, "model": "engine",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}}


# ---------------------------------------------------------------- 1. detection


def test_a_video_with_an_audio_track_is_detected_with_its_duration(speech_video):
    """`afinfo` opens the container's audio track alone — headers only, no decode."""
    secs = adapter._duration_via_afinfo(speech_video)
    assert 7.5 < secs < 8.5, secs


def test_a_silent_video_is_detected_and_never_converted(silent_video):
    """The case that must be free and silent: no audio track, no afconvert, no error."""
    assert adapter._duration_via_afinfo(silent_video) == -1.0
    tmp = []
    try:
        wav, secs = adapter._video_soundtrack(silent_video, tmp)
    finally:
        adapter._cleanup(tmp)
    assert wav is None and secs == -1.0
    assert tmp == [], "a conversion was attempted on a video with no audio track"


def test_afinfo_duration_is_read_from_the_full_output():
    if shutil.which("afinfo") is None:
        pytest.skip("afinfo is macOS-only; the helper under test shells to it")
    wav = MEDIA_DIR / "afinfo_probe_1s.wav"
    wav.write_bytes(_wav_bytes(RATE))
    assert abs(adapter._duration_via_afinfo(wav) - 1.0) < 0.01


def test_the_extracted_soundtrack_is_16k_mono_pcm(speech_video):
    tmp = []
    try:
        wav, secs = adapter._video_soundtrack(speech_video, tmp)
        assert wav is not None and wav in tmp, "the temp file is not tracked for cleanup"
        with wave.open(str(wav)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
            assert w.getnframes() / RATE == pytest.approx(secs, abs=0.01)
        assert 7.5 < secs < 8.5, secs
    finally:
        adapter._cleanup(tmp)


def test_a_container_coreaudio_cannot_decode_is_treated_as_silent(monkeypatch, speech_video):
    """A soundtrack this endpoint cannot read must never turn a video request that works today
    into a 400: it is logged and the frames go on their own."""
    def boom(src, tmp):
        raise adapter.MediaError("audio conversion failed: nope")

    monkeypatch.setattr(adapter, "_to_wav16k", boom)
    wav, secs = adapter._video_soundtrack(speech_video, [])
    assert wav is None and secs == -1.0


# ---------------------------------------------------------------- 2. the parts list


def test_a_video_with_audio_gets_an_input_audio_part_after_its_frames(fake_model, speech_video):
    engine_body, prep = _normalize(_body([video_part(speech_video)]))
    # The second text part is the note about the soundtrack, in the user turn.
    assert _parts(engine_body) == ["video_url", "input_audio", "text", "text"], _parts(engine_body)
    clips = _audio_clips(engine_body)
    assert len(clips) == 1
    with wave.open(io.BytesIO(clips[0])) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
        assert 7.5 < w.getnframes() / RATE < 8.5
    assert prep.video_audio == "attached" and 7.5 < prep.video_audio_seconds < 8.5
    assert prep.sample_counts == [_frames(clips[0])], "the soundtrack bypassed the audio gate"
    assert adapter._state["video_soundtracks_attached"] == 1
    assert _user_texts(engine_body)[0] == adapter.VIDEO_AUDIO_NOTE
    assert engine_body["messages"][0]["role"] == "user", "the note must not create a system message"


def test_the_video_part_itself_is_untouched(fake_model, speech_video):
    engine_body, _ = _normalize(_body([video_part(speech_video)]))
    url = engine_body["messages"][-1]["content"][0]["video_url"]["url"]
    assert url == speech_video.resolve().as_uri()


def test_the_callers_system_message_survives_whole_and_the_note_is_in_the_user_turn(fake_model,
                                                                                    speech_video):
    """Box 2 sends ~224 words of system prompt on every attachment turn; it must survive whole.
    The note used to be merged into it, which on this runtime renders as a Python repr the model
    read back as its answer, so it now goes in the user turn that carries the video."""
    box2_block = "You are Feiwa. " + "Keep answers grounded in the attachment. " * 20
    body = _body([video_part(speech_video)])
    body["messages"] = [{"role": "system", "content": box2_block}] + body["messages"]
    engine_body, _ = _normalize(body)
    roles = [m["role"] for m in engine_body["messages"]]
    assert roles == ["system", "user"], roles
    assert _system_text(engine_body) == box2_block, "the caller's system block was altered"
    assert _user_texts(engine_body) == [adapter.VIDEO_AUDIO_NOTE,
                                        "What is said in this video? Quote the spoken words."]


def test_a_silent_video_behaves_exactly_as_before(fake_model, silent_video):
    """The whole no-regression case: no audio part, no note, no engine-visible difference."""
    if os.name == "nt":
        pytest.skip("the silent clip is sent as a file:// URL; the adapter's file-URL branch is POSIX (measured on Mac/Linux)")
    engine_body, prep = _normalize(_body([video_part(silent_video)]))
    assert _parts(engine_body) == ["video_url", "text"]
    assert _audio_clips(engine_body) == []
    assert prep.video_audio == "none" and prep.video_audio_seconds == 0.0
    assert engine_body["messages"][0]["role"] == "user", "a system note was added for nothing"
    assert adapter._state["video_soundtracks_attached"] == 0


def test_a_caller_supplied_audio_part_wins(fake_model, speech_video):
    """The caller decided what the model should hear; the soundtrack is not added on top."""
    caller = {"type": "input_audio",
              "input_audio": {"data": base64.b64encode(_wav_bytes(12345)).decode(), "format": "wav"}}
    engine_body, prep = _normalize(_body([video_part(speech_video), caller]))
    assert _parts(engine_body) == ["video_url", "input_audio", "text"]
    clips = _audio_clips(engine_body)
    assert len(clips) == 1 and _frames(clips[0]) == 12345, "the caller's clip was replaced"
    assert prep.video_audio == "off"
    assert adapter.VIDEO_AUDIO_NOTE not in _system_text(engine_body)


@pytest.mark.parametrize("value", ["off", "OFF", False, 0])
def test_video_audio_off_restores_frames_only(fake_model, speech_video, value):
    engine_body, prep = _normalize(_body([video_part(speech_video)], video_audio=value))
    assert _parts(engine_body) == ["video_url", "text"]
    assert prep.video_audio == "off"
    assert "video_audio" not in engine_body, "the Box 3 extension reached the engine"


def test_video_audio_on_is_the_default_and_also_accepted_explicitly(fake_model, speech_video):
    engine_body, prep = _normalize(_body([video_part(speech_video)], video_audio="on"))
    assert prep.video_audio == "attached"
    assert "video_audio" not in engine_body


def test_a_bad_video_audio_value_is_a_400(fake_model, speech_video):
    with pytest.raises(adapter.HTTPException) as excinfo:
        _normalize(_body([video_part(speech_video)], video_audio="sometimes"))
    assert excinfo.value.status_code == 400 and "video_audio" in str(excinfo.value.detail)


def test_the_instance_switch_turns_it_off_for_every_request(monkeypatch, fake_model, speech_video):
    """OMNI_VIDEO_AUDIO=0 is the operator's kill switch; `auto` resolves it off on the primary
    replica, whose Qwen3.8 template takes no audio item (section 7)."""
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", False)
    engine_body, prep = _normalize(_body([video_part(speech_video)]))
    assert _parts(engine_body) == ["video_url", "text"] and prep.video_audio == "off"


def test_the_soundtrack_goes_through_the_unk_length_gate(monkeypatch, fake_model, speech_video):
    """A soundtrack is a clip like any other: the <unk> length rule has to pad it when its length would
    leave a masked encoder frame. 60,186 samples is the measured failing class (k = 376)."""
    poisoned = adapter.MEDIA_TMP / "soundtrack-k376.wav"
    poisoned.write_bytes(_wav_bytes(60186))

    def fake_soundtrack(path, tmp):
        return poisoned, 60186 / RATE

    monkeypatch.setattr(adapter, "_video_soundtrack", fake_soundtrack)
    try:
        engine_body, prep = _normalize(_body([video_part(speech_video)]))
    finally:
        poisoned.unlink(missing_ok=True)
    assert _frames(_audio_clips(engine_body)[0]) == 60186 + 160
    assert prep.sample_counts == [60186 + 160]


def test_a_soundtrack_past_the_encoder_ceiling_is_omitted_not_rejected(monkeypatch, fake_model,
                                                                      speech_video):
    """`chunking: "off"` with a two-hour video: the frames are still a good answer to most
    questions, so the request goes through with a note saying the sound was left out."""
    long_wav = adapter.MEDIA_TMP / "soundtrack-long.wav"
    long_wav.write_bytes(_wav_bytes(RATE))

    def fake_soundtrack(path, tmp):
        return long_wav, 7200.0

    monkeypatch.setattr(adapter, "_video_soundtrack", fake_soundtrack)
    try:
        engine_body, prep = _normalize(_body([video_part(speech_video)]))
    finally:
        long_wav.unlink(missing_ok=True)
    assert _parts(engine_body) == ["video_url", "text", "text"]
    assert prep.video_audio == "omitted_too_long" and prep.video_audio_seconds == 7200.0
    note = _user_texts(engine_body)[0]
    assert "was not included" in note and "399" in note
    assert engine_body["messages"][0]["role"] == "user"


@pytest.mark.parametrize("parts,text", [
    ([], "What is 7 times 6?"),
    ([{"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}], "Describe this."),
])
def test_text_and_image_requests_are_untouched(fake_model, parts, text):
    """Nothing about a request without a video changes — not the parts, not the system message,
    and no `media` object on the answer."""
    if parts:
        parts = [{"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(make_image_fixture().read_bytes()).decode()}}]
    engine_body, prep = _normalize(_body(parts, text=text))
    assert prep.video_audio is None and adapter._media_report(prep) is None
    assert engine_body["messages"][0]["role"] == "user"
    assert _parts(engine_body) == [p["type"] for p in parts] + ["text"]


def test_an_audio_only_request_is_untouched(fake_model, audio_wav):
    part = {"type": "input_audio",
            "input_audio": {"data": base64.b64encode(audio_wav.read_bytes()).decode(), "format": "wav"}}
    engine_body, prep = _normalize(_body([part], text="Transcribe this."))
    assert _parts(engine_body) == ["input_audio", "text"]
    assert prep.video_audio is None and len(prep.sample_counts) == 1


# ---------------------------------------------------------------- 3. what the response says


def test_the_answer_reports_what_the_model_was_given(monkeypatch, fake_model, speech_video):
    async def fake_post(engine_body):
        return 200, _answer()

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    out = asyncio.run(adapter.chat_completions(_Req(_body([video_part(speech_video)]))))
    payload = json.loads(bytes(out.body))
    assert payload["media"]["video_audio"] == "attached"
    assert 7.5 < payload["media"]["video_audio_seconds"] < 8.5
    assert payload["model"] == adapter.SERVED_NAME


def test_a_request_without_video_has_no_media_object(monkeypatch, fake_model):
    async def fake_post(engine_body):
        return 200, _answer("42")

    monkeypatch.setattr(adapter, "_post_engine", fake_post)
    out = asyncio.run(adapter.chat_completions(_Req(_body([], text="What is 7 times 6?"))))
    assert "media" not in json.loads(bytes(out.body))


def test_a_streamed_answer_carries_the_media_object_on_its_first_chunk(monkeypatch, fake_model,
                                                                      speech_video):
    class _StreamResponse:
        status_code = 200

        async def aiter_lines(self):
            head = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "engine"}
            for d in ["Pineapple ", "lighthouse."]:
                yield "data: " + json.dumps({**head, "choices": [
                    {"index": 0, "delta": {"content": d}, "finish_reason": None}]})
                yield ""
            yield "data: [DONE]"
            yield ""

        async def aread(self):
            return b""

        async def aclose(self):
            pass

    async def fake_send(req, **kw):
        return _StreamResponse()

    monkeypatch.setattr(adapter._client, "send", fake_send)

    async def run():
        out = await adapter.chat_completions(_Req(_body([video_part(speech_video)], stream=True)))
        return [f async for f in out.body_iterator]

    frames = [f for f in asyncio.run(run()) if f.startswith("data: ") and "[DONE]" not in f]
    first = json.loads(frames[0][len("data: "):])
    assert first["media"]["video_audio"] == "attached"
    assert all("media" not in json.loads(f[len("data: "):]) for f in frames[1:]), "repeated on every chunk"
    assert adapter._state["inflight"] == 0 and adapter._sem._value == adapter.MAX_INFLIGHT


def test_health_counts_attached_soundtracks(monkeypatch):
    async def no_engine():
        return None

    monkeypatch.setattr(adapter, "_engine_health", no_engine)
    adapter._state["video_soundtracks_attached"] = 7
    assert asyncio.run(adapter.health())["video_soundtracks_attached"] == 7


def test_health_says_null_when_the_instance_has_it_off(monkeypatch):
    async def no_engine():
        return None

    monkeypatch.setattr(adapter, "_engine_health", no_engine)
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", False)
    assert asyncio.run(adapter.health())["video_soundtracks_attached"] is None


# ---------------------------------------------------------------- 4. chunked video
#
# A video past OMNI_VIDEO_MAX_SECONDS is cut into segments, each its own engine call, so
# each one needs its own slice of the soundtrack — cut at the same boundaries as the frames.
# These drive the real splitter on the 8 s fixture with the segment length turned down, so the
# whole path (plan -> split -> slice -> per-segment normalisation) runs in a couple of seconds.


@pytest.fixture
def short_segments(monkeypatch):
    monkeypatch.setattr(adapter, "VIDEO_MAX_SECONDS", 3.0)
    monkeypatch.setattr(adapter, "VIDEO_CHUNK_SECONDS", 3.0)
    monkeypatch.setattr(adapter, "VIDEO_MIN_SEGMENT_SECONDS", 1.0)


def _run_chunked(body, monkeypatch):
    """(result, [engine body per segment]) with the engine replaced."""
    sent = []

    async def fake_complete(segment_body):
        """The real per-segment normalisation, with only the engine POST replaced."""
        tmp = []
        try:
            sent.append(await adapter._normalize_body({**segment_body, "stream": False},
                                                      tmp, adapter.AudioPrep()))
        finally:
            adapter._cleanup(tmp)
        return _answer(f"segment {len(sent)}")

    monkeypatch.setattr(adapter, "_engine_complete", fake_complete)

    async def run():
        tmp = []
        try:
            planned, long_parts = await adapter._plan_chunks(body, tmp)
            assert long_parts, "the video was not recognised as long"
            return await adapter._complete_chunked(planned, long_parts, tmp)
        finally:
            adapter._cleanup(tmp)

    return asyncio.run(run()), sent


def test_each_video_segment_gets_its_own_slice_of_the_soundtrack(fake_model, short_segments,
                                                                 speech_video, monkeypatch):
    """The slices are cut from the source soundtrack at the frame boundaries, so segment i's
    audio is exactly the audio of segment i's pictures — byte for byte."""
    result, sent = _run_chunked(_body([video_part(speech_video)], chunking="concat"), monkeypatch)
    info = result["chunking"]
    assert info["kind"] == "video" and len(info["segments"]) == 3, info
    assert info["video_audio"] == "attached" and 7.5 < info["video_audio_seconds"] < 8.5
    assert [round(s["end"] - s["start"]) for s in info["segments"]] == [3, 3, 2]
    assert [round(s["audio_seconds"]) for s in info["segments"]] == [3, 3, 2], info["segments"]

    tmp = []
    try:
        full, _secs = adapter._video_soundtrack(speech_video, tmp)
        with wave.open(str(full)) as w:
            source = w.readframes(w.getnframes())
    finally:
        adapter._cleanup(tmp)
    for i, (segment, body) in enumerate(zip(info["segments"], sent)):
        assert _parts(body) == ["video_url", "input_audio", "text", "text"], (i, _parts(body))
        clip = _audio_clips(body)[0]
        with wave.open(io.BytesIO(clip)) as w:
            got = w.readframes(w.getnframes())
        want = source[int(segment["start"] * RATE) * 2: int(segment["end"] * RATE) * 2]
        assert got[:len(want)] == want, f"segment {i} carries the wrong audio"
        # The only thing allowed on top is the <unk> length rule's 10 ms of silence.
        assert 0 <= (len(got) - len(want)) // 2 <= adapter.AUDIO_PAD_SAMPLES, len(got) - len(want)
        assert not adapter._mel_frame_masked(len(got) // 2), f"segment {i} ends in a masked frame"
        assert _user_texts(body)[0] == adapter.VIDEO_AUDIO_NOTE
        assert adapter.VIDEO_AUDIO_NOTE not in _system_text(body)
    assert adapter._state["video_soundtracks_attached"] == 1, (
        "one recording, however many slices it was cut into")


def test_a_chunked_silent_video_is_unchanged(fake_model, short_segments, silent_video, monkeypatch):
    if os.name == "nt":
        pytest.skip("the silent clip is sent as a file:// URL; the adapter's file-URL branch is POSIX (measured on Mac/Linux)")
    result, sent = _run_chunked(_body([video_part(silent_video)], chunking="concat"), monkeypatch)
    assert result["chunking"]["video_audio"] == "none"
    assert all(_parts(b) == ["video_url", "text"] for b in sent), [_parts(b) for b in sent]
    assert all(s["audio_seconds"] == 0.0 for s in result["chunking"]["segments"])


def test_chunked_video_audio_off(fake_model, short_segments, speech_video, monkeypatch):
    result, sent = _run_chunked(_body([video_part(speech_video)], chunking="concat",
                                      video_audio="off"), monkeypatch)
    assert result["chunking"]["video_audio"] == "off"
    assert all(_parts(b) == ["video_url", "text"] for b in sent), [_parts(b) for b in sent]


def test_a_chunked_audio_recording_reports_no_video_audio(fake_model, monkeypatch):
    """`video_audio` belongs to video: a long audio recording's chunking object must not grow a
    field about a modality it does not have."""
    if os.name == "nt":
        pytest.skip("the recording is sent as a file:// URL; the adapter's file-URL branch is POSIX (measured on Mac/Linux)")
    if shutil.which("afconvert") is None:
        pytest.skip("the adapter converts the recording with CoreAudio's afconvert (macOS only)")
    long_wav = MEDIA_DIR / "video_audio_long_probe.wav"
    if not long_wav.exists():
        with wave.open(str(long_wav), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
            w.writeframes(b"\x00\x00" * int(RATE * (adapter.AUDIO_MAX_SECONDS + 30)))
    part = {"type": "audio_url", "audio_url": {"url": long_wav.resolve().as_uri()}}
    result, sent = _run_chunked(_body([part], text="Transcribe this.", chunking="concat"), monkeypatch)
    assert result["chunking"]["kind"] == "audio"
    assert "video_audio" not in result["chunking"], result["chunking"]
    assert all(_parts(b) == ["input_audio", "text"] for b in sent)


# ---------------------------------------------------------------- 5. the cost, measured
#
# Prefill is this box's constraint (the box brief), so the price of the soundtrack is measured,
# not assumed: the same 60 s clip, with and without it, through the new code against the live
# engine. 12.5 encoder positions per second of audio against ~296 tokens per sampled frame means
# the sound is the small half of the bill — but it is measured every time this runs.


def _engine_requests(bodies, timeout=1800.0):
    """POST each body through the adapter to the REAL engine, in one event loop.

    httpx pools its connections against the loop that opened them and `asyncio.run` closes its
    loop when it returns, so a second `asyncio.run` reusing the module-level client dies with
    "Event loop is closed". Every engine-touching test therefore runs all its requests in one
    loop, against a client created and closed inside it.
    """
    import httpx

    async def run():
        saved, out = adapter._client, []
        adapter._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0))
        try:
            for body in bodies:
                t0 = time.time()
                resp = await adapter.chat_completions(_Req(body))
                out.append((resp.status_code, json.loads(bytes(resp.body)), time.time() - t0))
            return out
        finally:
            await adapter._client.aclose()
            adapter._client = saved

    return asyncio.run(run())


@pytest.fixture(scope="module")
def speech_video_60s():
    video = make_video_fixture(60, name="red_ball_60s.mp4")
    wav = make_speech_timeline_wav(
        60, [(t, "The red ball keeps rolling across the screen.") for t in range(2, 56, 8)],
        "speech_timeline_60s.wav")
    return mux_audio_into_video(video, wav, "speech_video_60s.mp4")


@pytest.mark.usefixtures("replica_must_be_cold")
def test_soundtrack_ingest_cost_for_a_60s_clip(speech_video_60s):
    """Wall-clock and prompt tokens for a 60 s clip with and without its soundtrack, against the
    real engine, through the new code in-process (the live adapter still predates it)."""
    require_engine()
    labels = ("frames_only", "with_soundtrack")
    bodies = [_body([video_part(speech_video_60s)],
                    text="Describe what happens in this clip in one sentence.",
                    chunking="off", max_tokens=48, **extra)
              for extra in ({"video_audio": "off"}, {})]
    measured = {}
    for label, (status, payload, dt) in zip(labels, _engine_requests(bodies)):
        assert status == 200, payload
        measured[label] = {"seconds": round(dt, 1),
                           "prompt_tokens": payload["usage"]["prompt_tokens"],
                           "video_audio": payload["media"]["video_audio"]}
    assert measured["frames_only"]["video_audio"] == "off"
    assert measured["with_soundtrack"]["video_audio"] == "attached"
    overhead = (measured["with_soundtrack"]["seconds"] / measured["frames_only"]["seconds"]) - 1
    record_measurement("video_audio_60s_frames_only_seconds", measured["frames_only"]["seconds"])
    record_measurement("video_audio_60s_with_soundtrack_seconds", measured["with_soundtrack"]["seconds"])
    record_measurement("video_audio_60s_frames_only_prompt_tokens", measured["frames_only"]["prompt_tokens"])
    record_measurement("video_audio_60s_with_soundtrack_prompt_tokens", measured["with_soundtrack"]["prompt_tokens"])
    record_measurement("video_audio_60s_ingest_overhead_pct", round(overhead * 100, 1))
    assert overhead < 0.25, (
        f"a 60 s soundtrack added {overhead * 100:.0f}% to ingest ({measured}); the design review "
        "records it as small — re-measure and report before leaving the default on")


@pytest.mark.usefixtures("replica_must_be_cold")
def test_the_engine_answers_a_speech_video_with_the_spoken_words(speech_video):
    """The bug itself, end to end against the real engine, in-process: the words are only in the
    sound, and the picture says something else entirely (FEIWA)."""
    require_engine()
    body = _body([video_part(speech_video)], chunking="off", max_tokens=48)
    (status, payload, _dt), = _engine_requests([body])
    assert status == 200, payload
    text = (payload["choices"][0]["message"]["content"] or "").lower()
    assert payload["media"]["video_audio"] == "attached", payload["media"]
    assert any(w in text for w in SPEECH_VIDEO_WORDS), f"the soundtrack did not reach the model: {text!r}"
    record_measurement("video_audio_in_process_answer", text[:120])


# ---------------------------------------------------------------- 6. live service
#
# The running adapter keeps the code it was last kickstarted on, so these skip until
# `ai.feiwa.box3.omni` is restarted (sudo) rather than reporting a fix :8001 has never seen.

LIVE = pytest.mark.skipif(not adapter_running_current_code(), reason=ADAPTER_OLD_CODE_REASON)


def _ask(parts, text, max_tokens=64, timeout=900, **extra):
    body = {"model": "omni", "max_tokens": max_tokens, "temperature": 0.0, "chunking": "off",
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": list(parts) + [{"type": "text", "text": text}]}]}
    body.update(extra)
    status, payload = http_status(f"{OMNI_URL}/v1/chat/completions", body, timeout=timeout)
    assert status == 200, f"HTTP {status}: {str(payload)[:400]}"
    return completion_text(payload), payload


@LIVE
@pytest.mark.usefixtures("replica_must_be_cold")
def test_live_a_speech_video_is_answered_with_the_spoken_words(omni, speech_video):
    text, payload = _ask([video_part(speech_video)],
                         "What is said in this video? Quote the spoken words.")
    assert payload["media"]["video_audio"] == "attached", payload.get("media")
    assert any(w in text.lower() for w in SPEECH_VIDEO_WORDS), text
    record_measurement("video_audio_live_answer", text[:120])


@LIVE
@pytest.mark.usefixtures("replica_must_be_cold")
def test_live_a_silent_video_still_describes_the_picture(omni, silent_video):
    text, payload = _ask([video_part(silent_video)],
                         "Describe this video: what object is shown and what colour is it?")
    assert payload["media"]["video_audio"] == "none", payload.get("media")
    assert "red" in text.lower(), text


@LIVE
@pytest.mark.usefixtures("replica_must_be_cold")
def test_live_the_soundtrack_is_counted_on_health(omni, speech_video):
    before = http_json(f"{OMNI_URL}/health", timeout=10)["video_soundtracks_attached"]
    _ask([video_part(speech_video)], "What is said here?")
    after = http_json(f"{OMNI_URL}/health", timeout=10)["video_soundtracks_attached"]
    assert after == before + 1, (before, after)


@LIVE
@pytest.mark.usefixtures("replica_must_be_cold")
def test_live_a_long_speech_video_hears_its_late_segment(omni):
    """5 minutes of talking video through /v1/jobs: `walrus` is spoken once, at 4:10, so it is in
    the THIRD segment only. An answer that names it proves each segment carried its own slice."""
    clip = make_long_speech_video_fixture()
    body = {"model": "omni", "max_tokens": 400, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [
                video_part(clip),
                {"type": "text", "text": "Transcribe everything that is said in this video."}]}]}
    req = urllib.request.Request(f"{OMNI_URL}/v1/jobs", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    jid = json.loads(urllib.request.urlopen(req, timeout=120).read())["id"]
    deadline = time.time() + 2400
    while time.time() < deadline:
        job = http_json(f"{OMNI_URL}/v1/jobs/{jid}", timeout=10)
        if job["status"] in ("done", "error"):
            break
        time.sleep(5)
    assert job["status"] == "done", job.get("error")
    info = job["result"]["chunking"]
    assert info["kind"] == "video" and len(info["segments"]) == 3, info
    assert info["video_audio"] == "attached", info
    assert [round(s["audio_seconds"]) for s in info["segments"]] == [120, 120, 60], info["segments"]
    text = completion_text(job["result"]).lower()
    record_measurement("video_audio_chunked_300s_answer", text[:300])
    record_measurement("video_audio_chunked_300s_wall_seconds", info["wall_seconds"])
    assert LATE_CUE_WORD in text, f"the late segment's soundtrack never reached the model: {text!r}"
    assert EARLY_CUE_WORD in text, text


# ---------------------------------------------------------------- 7. only for an engine model that takes audio

QWEN_TYPE, OMNI_TYPE = "qwen3_5", "NemotronH_Nano_Omni_Reasoning_V3"


def _model_dir(tmp_path, model_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type, "hidden_size": 8}))
    return str(tmp_path)


@pytest.mark.parametrize("env", [None, "", "auto", "AUTO", " auto "])
def test_auto_is_off_for_the_replicas_qwen_model(tmp_path, env):
    assert adapter._resolve_video_audio(env, _model_dir(tmp_path, QWEN_TYPE)) == (
        False, "auto: model_type qwen3_5 takes no audio")


@pytest.mark.parametrize("env", [None, "auto"])
def test_auto_is_on_for_the_nemotron_omni_model(tmp_path, env):
    assert adapter._resolve_video_audio(env, _model_dir(tmp_path, OMNI_TYPE)) == (
        True, "auto: model_type nemotronh_nano_omni_reasoning_v3")


@pytest.mark.parametrize("model_type", [QWEN_TYPE, OMNI_TYPE])
def test_env_1_and_0_override_auto(tmp_path, model_type):
    d = _model_dir(tmp_path, model_type)
    assert adapter._resolve_video_audio("1", d) == (True, "env OMNI_VIDEO_AUDIO=1")
    assert adapter._resolve_video_audio("0", d) == (False, "env OMNI_VIDEO_AUDIO=0")
    assert adapter._resolve_video_audio("yes", d) == (False, "env OMNI_VIDEO_AUDIO=yes"), "anything but 1 is off"


def test_auto_is_off_without_a_readable_config(tmp_path):
    on, why = adapter._resolve_video_audio(None, str(tmp_path))            # no config.json
    assert not on and why.startswith("auto: ") and "config.json unreadable (FileNotFoundError)" in why, why
    (tmp_path / "config.json").write_text("{not json")
    on, why = adapter._resolve_video_audio("auto", str(tmp_path))
    assert not on and "config.json unreadable (JSONDecodeError)" in why, why
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 8}))
    assert adapter._resolve_video_audio(None, str(tmp_path)) == (
        False, f"auto: {tmp_path}/config.json has no model_type")
    (tmp_path / "config.json").write_text("[1, 2]")
    on, why = adapter._resolve_video_audio(None, str(tmp_path))
    assert not on and "unreadable (AttributeError)" in why, why


@pytest.mark.parametrize("env", [None, "auto"])
def test_auto_is_off_when_the_engine_model_is_unset(env):
    assert adapter._resolve_video_audio(env, None) == (False, "auto: OMNI_ENGINE_MODEL unset, model_type unknown")
    assert adapter._resolve_video_audio(env, "") == (False, "auto: OMNI_ENGINE_MODEL unset, model_type unknown")


def test_the_installed_models_resolve_as_the_daemons_will():
    """The real model directories the two launchd instances point OMNI_ENGINE_MODEL at."""
    models = BOX3_HOME / "models"
    cases = {"Nemotron-3-Nano-Omni-30B-Abliterated-MM-4bit": True, "Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit": True,
             "Huihui-Qwen3.8-27B-abliterated-4bit": False, "Qwen3.8-27B-4bit": False, "Qwen3.6-27B-4bit": False}
    present = {n: on for n, on in cases.items() if (models / n / "config.json").exists()}
    if not present:
        pytest.skip(f"no model directories under {models}")
    for name, on in present.items():
        assert adapter._resolve_video_audio(None, str(models / name))[0] is on, name


def test_the_import_time_switch_is_this_process_envs_resolution():
    """The module wires its switch through `_resolve_video_audio` (VIDEO_AUDIO_ENABLED itself is
    patched on by this file's `omni_instance` fixture, so the reason is what is compared)."""
    assert adapter.VIDEO_AUDIO_REASON == adapter._resolve_video_audio(
        os.environ.get("OMNI_VIDEO_AUDIO"), adapter.ENGINE_MODEL)[1]


def test_audio_model_types_mirror_the_engines_system_as_text_models():
    """Same two spellings in both places: a new omni type has to be added to both, on purpose."""
    pytest.importorskip("mlx_vlm")
    engine = importlib.import_module("engine")
    assert adapter.AUDIO_MODEL_TYPES == engine.SYSTEM_AS_TEXT_MODELS


@pytest.mark.parametrize("value", [None, "on", True, "auto"])
def test_on_the_replica_a_request_asking_for_audio_still_gets_frames_only(monkeypatch, fake_model, speech_video,
                                                                          value):
    """Never a 400: the instance switch decides, a request can only turn it off."""
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", False)
    extra = {} if value is None else {"video_audio": value}
    engine_body, prep = _normalize(_body([video_part(speech_video)], **extra))
    assert _parts(engine_body) == ["video_url", "text"] and prep.video_audio == "off"
    assert "video_audio" not in engine_body


def test_health_reports_the_switch_and_why(monkeypatch):
    async def no_engine():
        return None

    monkeypatch.setattr(adapter, "_engine_health", no_engine)
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", False)
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_REASON", "auto: model_type qwen3_5 takes no audio")
    h = asyncio.run(adapter.health())
    assert (h["video_audio"], h["video_audio_reason"], h["video_soundtracks_attached"]) == (
        "off", "auto: model_type qwen3_5 takes no audio", None)
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", True)
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_REASON", "auto: model_type nemotronh_nano_omni_reasoning_v3")
    adapter._state["video_soundtracks_attached"] = 3
    h = asyncio.run(adapter.health())
    assert (h["video_audio"], h["video_audio_reason"], h["video_soundtracks_attached"]) == (
        "on", "auto: model_type nemotronh_nano_omni_reasoning_v3", 3)

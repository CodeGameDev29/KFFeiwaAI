"""


1. "Describe everything you see and hear in this clip ..." on a video WITH a soundtrack came back as
   the transcript alone — no word about the frames (and "what do you see and hear?" got the frames
   alone). The engine renders every user turn as frames, then `<so_embedding>`, then the text, and
   nothing told the model which media was which or that the question wanted both.
2. The adapter's soundtrack note came back AS the answer. The note went into the system message,
   and mlx-vlm 0.6.17 hands a system message to this model's chat template as a list
   (prompt_utils LIST_WITH_IMAGE_TYPE), which the template prints with `| string`: the model read
   `[{'type': 'text', 'text': '<note>', 'content': '<note>'}]` — the sentence twice — and wrote it
   back in transcription mode. Measured on the live engine: the old note cost 80 prompt tokens
   (4,919 vs 4,839), exactly the repr's count; as a plain string it would have cost 37.

The fix: the note goes into the user turn that carries the video, as its first text part, and says
which media is which and to answer in two parts when the question is about the whole clip.

Sections: (1) the parts list the adapter builds, in-process; (2) that request rendered through
mlx-vlm's own prompt path with the live model's template (tokenizer files only, no weights); (3)
the real engine through the adapter code in-process; (4) the live service, skipped until
`ai.feiwa.box3.omni` is restarted onto this code.
"""
import asyncio
import importlib
import os
import sys
from pathlib import Path

import pytest

from conftest import (
    ADAPTER_OLD_CODE_REASON, BOX3_HOME, OMNI_URL, SPEECH_VIDEO_WORDS, adapter_running_current_code,
    completion_text, http_status, make_speech_timeline_wav, make_speech_video_fixture,
    make_video_fixture, mux_audio_into_video, record_measurement, require_engine,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test

SEE_AND_HEAR = ("Describe everything you see and hear in this clip in full detail, "
                "including a verbatim transcript of the speech.")
BOX2_BLOCK = "You are Feiwa. " + "Keep answers grounded in the attachment. " * 20
# What the pre-fix note said; it must never reach an answer.
OLD_NOTE_FRAGMENT = "the sound and the frames are the same clip"


@pytest.fixture(scope="module")
def speech_video():
    """8 s: a red ball rolls, FEIWA appears; the soundtrack says "pineapple lighthouse"."""
    return make_speech_video_fixture()


@pytest.fixture(scope="module")
def silent_video():
    return make_video_fixture()


@pytest.fixture(scope="module")
def speech_video_60s():
    video = make_video_fixture(60, name="red_ball_60s.mp4")
    wav = make_speech_timeline_wav(
        60, [(t, "The red ball keeps rolling across the screen.") for t in range(2, 56, 8)],
        "speech_timeline_60s.wav")
    return mux_audio_into_video(video, wav, "speech_video_60s.mp4")


@pytest.fixture(autouse=True)
def isolate_adapter_state():
    state = dict(adapter._state)
    yield
    adapter._state.clear(); adapter._state.update(state)


@pytest.fixture(autouse=True)
def omni_instance(monkeypatch):
    """These rows are the omni instance's (soundtracks on). The in-process module resolves
    OMNI_VIDEO_AUDIO=auto from OMNI_ENGINE_MODEL, which a test run does not set (-> off)."""
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", True)


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setitem(adapter._state, "engine_model", "/fake/model")


def video_part(path):
    return {"type": "video_url", "video_url": {"url": Path(path).resolve().as_uri()}}


def _body(parts, text=SEE_AND_HEAR, system=None, **extra):
    msgs = [{"role": "user", "content": list(parts) + [{"type": "text", "text": text}]}]
    if system is not None:
        msgs.insert(0, {"role": "system", "content": system})
    body = {"model": adapter.SERVED_NAME, "max_tokens": 64, "temperature": 0.0, "chunking": "off",
            "messages": msgs}
    body.update(extra)
    return body


def _normalize(body):
    prep, tmp = adapter.AudioPrep(), []
    try:
        return asyncio.run(adapter._normalize_body(body, tmp, prep)), prep
    finally:
        adapter._cleanup(tmp)


def _texts(message):
    return [p["text"] for p in message["content"] if isinstance(p, dict) and p.get("type") == "text"]


def _all_text(engine_body):
    out = []
    for m in engine_body["messages"]:
        c = m.get("content")
        out += [c] if isinstance(c, str) else _texts(m)
    return "\n".join(out)


# ---------------------------------------------------------------- 1. the parts list


def test_the_note_is_in_the_user_turn_and_no_system_message_is_added(fake_model, speech_video):
    engine_body, prep = _normalize(_body([video_part(speech_video)]))
    assert prep.video_audio == "attached"
    assert [m["role"] for m in engine_body["messages"]] == ["user"], engine_body["messages"]
    user = engine_body["messages"][0]
    assert [p["type"] for p in user["content"]] == ["video_url", "input_audio", "text", "text"]
    assert _texts(user) == [adapter.VIDEO_AUDIO_NOTE, SEE_AND_HEAR], "the note must come first"


def test_the_callers_system_message_reaches_the_engine_byte_for_byte(fake_model, speech_video):
    """Box 2 sends ~224 words of system block on every attachment turn: it is passed on as sent."""
    engine_body, _ = _normalize(_body([video_part(speech_video)], system=BOX2_BLOCK))
    assert engine_body["messages"][0] == {"role": "system", "content": BOX2_BLOCK}
    assert _texts(engine_body["messages"][1]) == [adapter.VIDEO_AUDIO_NOTE, SEE_AND_HEAR]


def test_the_note_is_the_first_text_whatever_order_the_caller_used(fake_model, speech_video):
    """The template renders media first and then the turn's text parts in order, so "the
    question below" holds only if the note is the first text part."""
    body = {"model": adapter.SERVED_NAME, "max_tokens": 64, "chunking": "off", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Here is a clip."}, video_part(speech_video),
                                     {"type": "text", "text": "What do you see and hear?"}]}]}
    engine_body, _ = _normalize(body)
    assert _texts(engine_body["messages"][0]) == [
        adapter.VIDEO_AUDIO_NOTE, "Here is a clip.", "What do you see and hear?"]


def test_the_note_names_both_media_and_asks_for_both(fake_model):
    note = adapter.VIDEO_AUDIO_NOTE.lower()
    assert "frames" in note and "soundtrack" in note and "two parts" in note, note


def test_a_silent_or_opted_out_video_gets_no_note(fake_model, speech_video, silent_video):
    for body in (_body([video_part(silent_video)]), _body([video_part(speech_video)], video_audio="off")):
        engine_body, _ = _normalize(body)
        assert adapter.VIDEO_AUDIO_NOTE not in _all_text(engine_body)
        assert _texts(engine_body["messages"][-1]) == [SEE_AND_HEAR]


def test_the_omitted_soundtrack_note_is_in_the_user_turn_too(monkeypatch, fake_model, speech_video):
    long_wav = adapter.MEDIA_TMP / "note-soundtrack-long.wav"
    long_wav.parent.mkdir(parents=True, exist_ok=True)
    long_wav.write_bytes(b"RIFF")

    monkeypatch.setattr(adapter, "_video_soundtrack", lambda path, tmp: (long_wav, 7200.0))
    try:
        engine_body, prep = _normalize(_body([video_part(speech_video)]))
    finally:
        long_wav.unlink(missing_ok=True)
    assert prep.video_audio == "omitted_too_long"
    assert [m["role"] for m in engine_body["messages"]] == ["user"]
    assert _texts(engine_body["messages"][0]) == [adapter.VIDEO_AUDIO_OMITTED_NOTE, SEE_AND_HEAR]
    assert "399" in adapter.VIDEO_AUDIO_OMITTED_NOTE


def test_each_chunked_segment_carries_the_note_in_its_user_turn(monkeypatch, fake_model, speech_video):
    """A chunked video segment is handed its slice of the soundtrack; the note about it
    goes in the user turn as well, and the segment's system note keeps only the time range."""
    monkeypatch.setattr(adapter, "VIDEO_MAX_SECONDS", 3.0)
    monkeypatch.setattr(adapter, "VIDEO_CHUNK_SECONDS", 3.0)
    monkeypatch.setattr(adapter, "VIDEO_MIN_SEGMENT_SECONDS", 1.0)
    sent = []

    async def fake_complete(segment_body):
        tmp = []
        try:
            sent.append(await adapter._normalize_body({**segment_body, "stream": False}, tmp, adapter.AudioPrep()))
        finally:
            adapter._cleanup(tmp)
        return {"choices": [{"message": {"content": f"segment {len(sent)}"}, "finish_reason": "stop"}],
                "usage": {}}

    monkeypatch.setattr(adapter, "_engine_complete", fake_complete)

    async def run():
        tmp = []
        try:
            planned, long_parts = await adapter._plan_chunks(_body([video_part(speech_video)], chunking="concat"), tmp)
            return await adapter._complete_chunked(planned, long_parts, tmp)
        finally:
            adapter._cleanup(tmp)

    result = asyncio.run(run())
    assert result["chunking"]["video_audio"] == "attached" and len(sent) == 3
    for body in sent:
        system, user = body["messages"][0], body["messages"][-1]
        assert system["role"] == "system" and adapter.VIDEO_AUDIO_NOTE not in system["content"]
        assert "segment" in system["content"] and "soundtrack" in system["content"]
        assert [p["type"] for p in user["content"]] == ["video_url", "input_audio", "text", "text"]
        assert _texts(user) == [adapter.VIDEO_AUDIO_NOTE, SEE_AND_HEAR]


# ---------------------------------------------------------------- 2. the prompt the engine renders
#
# The adapter's request, rendered the way mlx_vlm.server 0.6.17 renders it (server/openai.py:
# text parts flattened with extract_text_from_content, media counted, apply_chat_template), with
# the live model's processor and chat template. Tokenizer files only: no weights are loaded.

MODEL_DIR = Path(os.environ.get("OMNI_MODEL_DIR",
                                BOX3_HOME / "models" / "Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit"))


@pytest.fixture(scope="module")
def renderer():
    if not (MODEL_DIR / "chat_template.jinja").exists():
        pytest.skip(f"no omni model at {MODEL_DIR}")
    # The engine's processor class is registered when the model module is imported; without it
    # AutoProcessor falls back to a plain tokenizer and the prompt is not the engine's.
    importlib.import_module("mlx_vlm.models.nemotron_h_nano_omni")
    # engine.py's patches, as the daemons run it (system message as text, test_26).
    importlib.import_module("engine")
    from mlx_vlm.prompt_utils import apply_chat_template, extract_text_from_content
    from mlx_vlm.utils import load_config, load_processor

    config, processor = load_config(MODEL_DIR), load_processor(MODEL_DIR, True)
    assert type(processor).__name__ == "NemotronHNanoOmniProcessor", type(processor).__name__

    def render(messages, num_images=4):
        flat, audios = [], 0
        for m in messages:
            c = m["content"]
            if isinstance(c, list):
                audios += sum(1 for p in c if isinstance(p, dict) and p.get("type") == "input_audio")
                c = extract_text_from_content(c)
            flat.append({"role": m["role"], "content": c})
        return apply_chat_template(processor, config, flat, num_images=num_images, num_audios=audios,
                                   enable_thinking=False)

    return render


def test_a_system_message_reaches_this_template_as_plain_text(renderer):
    prompt = renderer([{"role": "system", "content": "NOTE-XYZ"}, {"role": "user", "content": "hi"}], 0)
    assert prompt.startswith("<|im_start|>system\nNOTE-XYZ<|im_end|>\n"), prompt
    assert "[{'type'" not in prompt and prompt.count("NOTE-XYZ") == 1, prompt


def test_the_rendered_prompt_carries_the_note_once_as_plain_user_text(fake_model, renderer, speech_video):
    engine_body, _ = _normalize(_body([video_part(speech_video)]))
    prompt = renderer(engine_body["messages"])
    assert "[{'type'" not in prompt, prompt
    assert prompt.count(adapter.VIDEO_AUDIO_NOTE) == 1, prompt
    user = prompt.index("<|im_start|>user")
    audio, note, question = (prompt.index("<so_embedding>"), prompt.index(adapter.VIDEO_AUDIO_NOTE),
                             prompt.index(SEE_AND_HEAR))
    assert user < audio < note < question, prompt


def test_the_callers_system_block_is_still_rendered_and_the_note_is_not_in_it(fake_model, renderer,
                                                                            speech_video):
    engine_body, _ = _normalize(_body([video_part(speech_video)], system=BOX2_BLOCK))
    prompt = renderer(engine_body["messages"])
    system_turn = prompt[:prompt.index("<|im_start|>user")]
    assert adapter.VIDEO_AUDIO_NOTE not in system_turn and "Keep answers grounded" in system_turn
    assert prompt.count(adapter.VIDEO_AUDIO_NOTE) == 1


# ---------------------------------------------------------------- 3. the real engine, in-process
#
# The adapter code under test drives the REAL engine (127.0.0.1:8002) in-process, one request at a
# time, temperature 0. These are the two defects end to end; each failed on the pre-fix code.


def _engine_answer(body, timeout=900.0):
    import httpx

    class _Req:
        async def json(self):
            return body

    async def run():
        saved = adapter._client
        adapter._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0))
        try:
            return await adapter.chat_completions(_Req())
        finally:
            await adapter._client.aclose()
            adapter._client = saved

    import json
    resp = asyncio.run(run())
    payload = json.loads(bytes(resp.body))
    assert resp.status_code == 200, payload
    return (payload["choices"][0]["message"]["content"] or ""), payload


@pytest.mark.usefixtures("replica_must_be_cold")
def test_a_see_and_hear_question_gets_the_frames_and_the_sound(speech_video):
    """

    Temperature 0.2, the trial's setting. At exactly 0 (greedy) this one fixture sends the model
    into a frame-by-frame loop ("The red circle then moves to the center of the screen again...")
    that runs to max_tokens before it reaches the sound, with or without any note — a decoding
    behaviour of the model on a near-static clip, not prompt assembly."""
    require_engine()
    text, payload = _engine_answer(_body([video_part(speech_video)], max_tokens=600, temperature=0.2))
    low = text.lower()
    assert payload["media"]["video_audio"] == "attached"
    assert any(w in low for w in SPEECH_VIDEO_WORDS), f"the soundtrack is missing: {text!r}"
    assert any(w in low for w in ("red", "circle", "ball", "feiwa")), f"the frames are missing: {text!r}"
    record_measurement("video_audio_see_and_hear_answer", text[:300])


@pytest.mark.usefixtures("replica_must_be_cold")
def test_the_note_never_comes_back_as_the_answer(speech_video_60s):
    require_engine()
    text, payload = _engine_answer(_body([video_part(speech_video_60s)], max_tokens=400))
    low = text.lower()
    assert payload["media"]["video_audio"] == "attached"
    for fragment in (OLD_NOTE_FRAGMENT, "the images above are the frames", "recorded at the same time",
                     "the audio attached to this request"):
        assert fragment not in low, f"the adapter's note came back as the answer: {text[:300]!r}"
    assert any(w in low for w in ("red", "ball", "circle")), f"the frames are missing: {text[:300]!r}"
    record_measurement("video_audio_note_echo_60s_answer", text[:300])


# ---------------------------------------------------------------- 4. live service

LIVE = pytest.mark.skipif(not adapter_running_current_code(), reason=ADAPTER_OLD_CODE_REASON)


@LIVE
@pytest.mark.usefixtures("replica_must_be_cold")
def test_live_a_see_and_hear_question_gets_the_frames_and_the_sound(omni, speech_video):
    # 0.2, not 0: see test_a_see_and_hear_question_gets_the_frames_and_the_sound.
    body = {"model": "omni", "max_tokens": 600, "temperature": 0.2, "chunking": "off",
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [video_part(speech_video),
                                                      {"type": "text", "text": SEE_AND_HEAR}]}]}
    status, payload = http_status(f"{OMNI_URL}/v1/chat/completions", body, timeout=900)
    assert status == 200, payload
    text = completion_text(payload).lower()
    assert any(w in text for w in SPEECH_VIDEO_WORDS), text
    assert any(w in text for w in ("red", "circle", "ball", "feiwa")), text
    assert OLD_NOTE_FRAGMENT not in text and "the images above are the frames" not in text, text

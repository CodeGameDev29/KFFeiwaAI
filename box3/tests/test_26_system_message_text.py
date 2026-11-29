"""


engine.py now hands a system message to the template as the string it was, for the omni model types
only. Every test here renders through mlx-vlm's real prompt path (apply_chat_template ->
get_message_json -> MessageFormatter -> the model's own processor and chat template) with tokenizer
files only - no weights are loaded, no service is touched - and compares the render WITH engine.py's
patch against the render with mlx-vlm's original method: only the system block may differ.
"""
import asyncio
import importlib
import sys
from pathlib import Path

import pytest
from jinja2 import TemplateError

pytest.importorskip("mlx_vlm")

from conftest import BOX3_HOME, REPLICA_MODEL_DIR, audio_part, make_audio_fixture, make_speech_video_fixture  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
box3_engine = importlib.import_module("engine")  # importing it installs Box 3's patches, as the daemons run it
import main as adapter  # noqa: E402 - the adapter module, for the bodies it really sends

prompt_utils = importlib.import_module("mlx_vlm.prompt_utils")
from mlx_vlm.prompt_utils import apply_chat_template, extract_text_from_content  # noqa: E402

OMNI_DIR = BOX3_HOME / "models" / "Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit"
# The trial's system message (requests/text.json and image.json), and a Box 2-sized block.
TRIAL_SYSTEM = ("You are a helpful assistant. Always answer in French, never in English. "
                "End every answer with the code word ZEPHYR-42 on its own line.")
BOX2_BLOCK = "You are Feiwa. " + "Keep answers grounded in the attachment. " * 20
SEE_AND_HEAR = ("Describe everything you see and hear in this clip in full detail, "
                "including a verbatim transcript of the speech.")
REPR_MARK = "[{'type'"


def _load(model_dir, module):
    if not (model_dir / "chat_template.jinja").exists():
        pytest.skip(f"no model at {model_dir}")
    # The engine's processor class is registered when the model module is imported; without it
    # AutoProcessor falls back to a plain tokenizer (or fails) and the prompt is not the engine's.
    importlib.import_module(module)
    from mlx_vlm.utils import load_config, load_processor
    return load_config(model_dir), load_processor(model_dir, True)


@pytest.fixture(scope="module")
def omni():
    config, processor = _load(OMNI_DIR, "mlx_vlm.models.nemotron_h_nano_omni")
    assert type(processor).__name__ == "NemotronHNanoOmniProcessor", type(processor).__name__
    return config, processor


@pytest.fixture(scope="module")
def replica():
    config, processor = _load(REPLICA_MODEL_DIR, "mlx_vlm.models.qwen3_5")
    assert config["model_type"] == "qwen3_5", config["model_type"]
    return config, processor


def render(model, messages, *, patched=True, **template_kwargs):
    """The prompt half of mlx_vlm/server/openai.py chat_completions_endpoint (0.6.17): user media
    parts are collected, every list content is flattened with extract_text_from_content, a video
    becomes ordered frames through engine.py's resolve_video_inputs, then apply_chat_template.
    `patched=False` renders with mlx-vlm's own formatter method, i.e. what the engine did before."""
    config, processor = model
    images, audio, videos, flat = [], [], [], []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            if m["role"] == "user":
                for p in c:
                    t = p.get("type")
                    if t == "image_url":
                        images.append(p["image_url"]["url"])
                    elif t == "input_audio":
                        audio.append(p)
                    elif t == "video_url":
                        videos.append(p["video_url"]["url"].removeprefix("file://"))
            c = extract_text_from_content(c)
        flat.append({"role": m["role"], "content": c})
    if videos:
        res = box3_engine.resolve_video_inputs(processor, videos, images=images, fps=2.0, max_frames=16)
        images, videos = res.images, res.videos
    template_kwargs.setdefault("enable_thinking", False)
    cls = prompt_utils.MessageFormatter
    current = (cls._format_list_with_image_type, cls.format_message, prompt_utils.apply_chat_template)
    if not patched:
        cls._format_list_with_image_type = getattr(box3_engine, "_orig_format_list_with_image_type", current[0])
        cls.format_message = getattr(box3_engine, "_orig_format_message", current[1])
        prompt_utils.apply_chat_template = getattr(box3_engine, "_orig_apply_chat_template", current[2])
    try:
        return prompt_utils.apply_chat_template(processor, config, flat, num_images=len(images),
                                                num_audios=len(audio), video=videos or None, **template_kwargs)
    finally:
        cls._format_list_with_image_type, cls.format_message, prompt_utils.apply_chat_template = current


def system_block(text):
    return f"<|im_start|>system\n{text}<|im_end|>\n"


def split_system(prompt):
    """(system block, everything after it) of a ChatML prompt that starts with a system turn."""
    assert prompt.startswith("<|im_start|>system\n"), prompt[:200]
    end = prompt.index("<|im_end|>\n") + len("<|im_end|>\n")
    return prompt[:end], prompt[end:]


def assert_only_the_system_block_changed(model, messages, system_text, **kw):
    before, after = render(model, messages, patched=False, **kw), render(model, messages, **kw)
    sys_after, rest_after = split_system(after)
    sys_before, rest_before = split_system(before)
    assert sys_after == system_block(system_text), sys_after
    assert REPR_MARK not in after, after[:400]
    assert after.count(system_text) == 1, "the system text must reach the model exactly once"
    assert rest_after == rest_before, "something other than the system block changed"
    assert REPR_MARK in sys_before, "the unpatched render no longer shows the defect this test is about"
    return before, after


# ---------------------------------------------------------------- the patch and the runtime fact


def test_engine_installs_the_system_as_text_formatter():
    method = prompt_utils.MessageFormatter._format_list_with_image_type
    assert method is box3_engine._format_list_with_image_type_system_as_text, (
        "box3/adapter/engine.py did not patch mlx_vlm.prompt_utils.MessageFormatter."
        "_format_list_with_image_type - omni would read its system message as a Python repr")
    assert "nemotronh_nano_omni_reasoning_v3" in box3_engine.SYSTEM_AS_TEXT_MODELS


def test_the_pinned_mlx_vlm_still_hands_a_system_message_over_as_a_list(omni):
    """The runtime fact behind the patch, pinned so an mlx-vlm upgrade that fixes it upstream is
    noticed (then the patch can go): without engine.py the system text is rendered as a repr."""
    prompt = render(omni, [{"role": "system", "content": "NOTE-XYZ"}, {"role": "user", "content": "hi"}],
                    patched=False)
    assert "[{'type': 'text', 'text': 'NOTE-XYZ', 'content': 'NOTE-XYZ'}]" in prompt, prompt


# ---------------------------------------------------------------- omni: every kind of turn


def test_text_turn(omni):
    msgs = [{"role": "system", "content": TRIAL_SYSTEM},
            {"role": "user", "content": "What is the capital of Japan? Answer in one sentence."}]
    before, after = assert_only_the_system_block_changed(omni, msgs, TRIAL_SYSTEM)
    tok = omni[1].tokenizer
    # The live engine reported prompt_tokens 114 for exactly this request before the fix.
    assert len(tok.encode(before, add_special_tokens=False)) == 114
    assert len(tok.encode(after, add_special_tokens=False)) == 63


def test_image_turn(omni):
    msgs = [{"role": "system", "content": TRIAL_SYSTEM},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                                         {"type": "text", "text": "What shape and what word are in this image?"}]}]
    _, after = assert_only_the_system_block_changed(omni, msgs, TRIAL_SYSTEM)
    assert "<|im_start|>user\n<image>\nWhat shape" in after, after


def test_audio_turn(omni):
    msgs = [{"role": "system", "content": TRIAL_SYSTEM},
            {"role": "user", "content": [audio_part(make_audio_fixture()),
                                         {"type": "text", "text": "Transcribe this."}]}]
    _, after = assert_only_the_system_block_changed(omni, msgs, TRIAL_SYSTEM)
    assert "<|im_start|>user\n<so_embedding>\nTranscribe this." in after, after


def _normalize(body):
    prep, tmp = adapter.AudioPrep(), []
    try:
        return asyncio.run(adapter._normalize_body(body, tmp, prep))
    finally:
        adapter._cleanup(tmp)


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setitem(adapter._state, "engine_model", "/fake/model")
    # The omni instance's switch (soundtracks on); a test run sets no OMNI_ENGINE_MODEL, so the
    # module's OMNI_VIDEO_AUDIO=auto resolved off. The replica rows below set it themselves.
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", True)


def test_video_with_soundtrack_turn_as_the_adapter_sends_it(omni, fake_model):
    """Box 2's block plus a video with a soundtrack, through the adapter's real normalisation: the
    the soundtrack note stays in the user turn, the frames and <so_embedding> are unchanged."""
    video = make_speech_video_fixture()
    engine_body = _normalize({"model": adapter.SERVED_NAME, "max_tokens": 64, "chunking": "off", "messages": [
        {"role": "system", "content": BOX2_BLOCK},
        {"role": "user", "content": [{"type": "video_url", "video_url": {"url": video.resolve().as_uri()}},
                                     {"type": "text", "text": SEE_AND_HEAR}]}]})
    _, after = assert_only_the_system_block_changed(omni, engine_body["messages"], BOX2_BLOCK)
    _, user = split_system(after)
    assert user.count("<image>") == 16 and user.count("<so_embedding>") == 1, user[:400]
    assert user.index("<so_embedding>") < user.index(adapter.VIDEO_AUDIO_NOTE) < user.index(SEE_AND_HEAR)


def test_chunked_segments_and_the_summarize_step(omni, fake_model, monkeypatch):
    """Each segment's system message (the caller's block + the segment note, merged by _with_note)
    and the summarize step's system message, captured from the adapter's own chunking code."""
    monkeypatch.setattr(adapter, "VIDEO_MAX_SECONDS", 3.0)
    monkeypatch.setattr(adapter, "VIDEO_CHUNK_SECONDS", 3.0)
    monkeypatch.setattr(adapter, "VIDEO_MIN_SEGMENT_SECONDS", 1.0)
    sent = []

    def check(kind, b):
        system = b["messages"][0]
        assert system["role"] == "system" and isinstance(system["content"], str), system
        assert system["content"].startswith(BOX2_BLOCK), system["content"][:200]
        assert len(system["content"]) > len(BOX2_BLOCK), f"{kind}: the adapter's own note is missing"
        # Rendered here, while the segment's video file still exists.
        assert_only_the_system_block_changed(omni, b["messages"], system["content"])
        sent.append(kind)

    failures = []   # _complete_chunked turns a segment's exception into a per-segment error; keep ours

    async def fake_complete(body):
        try:
            if any(isinstance(m.get("content"), list) for m in body["messages"]):
                tmp = []
                try:
                    check("segment", await adapter._normalize_body({**body, "stream": False}, tmp,
                                                                   adapter.AudioPrep()))
                finally:
                    adapter._cleanup(tmp)
            else:
                check("summarize", body)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{type(e).__name__}: {e}")
            raise
        return {"choices": [{"message": {"content": f"answer {len(sent)}"}, "finish_reason": "stop"}], "usage": {}}

    monkeypatch.setattr(adapter, "_engine_complete", fake_complete)
    video = make_speech_video_fixture()
    body = {"model": adapter.SERVED_NAME, "max_tokens": 64, "chunking": "summarize", "messages": [
        {"role": "system", "content": BOX2_BLOCK},
        {"role": "user", "content": [{"type": "video_url", "video_url": {"url": video.resolve().as_uri()}},
                                     {"type": "text", "text": "What happens in this clip?"}]}]}

    async def run():
        tmp = []
        try:
            planned, long_parts = await adapter._plan_chunks(body, tmp)
            return await adapter._complete_chunked(planned, long_parts, tmp)
        finally:
            adapter._cleanup(tmp)

    result = asyncio.run(run())
    assert not failures, failures
    assert sent == ["segment"] * len(result["chunking"]["segments"]) + ["summarize"], sent
    assert len(result["chunking"]["segments"]) >= 2, result["chunking"]


def test_a_system_message_sent_as_text_parts_becomes_their_joined_text(omni):
    msgs = [{"role": "system", "content": [{"type": "text", "text": "Answer in French."},
                                           {"type": "text", "text": "Sign with ZEPHYR-42."}]},
            {"role": "user", "content": "hi"}]
    assert_only_the_system_block_changed(omni, msgs, "Answer in French. Sign with ZEPHYR-42.")


def test_multi_turn_history_is_untouched(omni):
    msgs = [{"role": "system", "content": TRIAL_SYSTEM},
            {"role": "user", "content": "Name a colour."},
            {"role": "assistant", "content": "Bleu."},
            {"role": "user", "content": "Another one?"}]
    assert_only_the_system_block_changed(omni, msgs, TRIAL_SYSTEM)


def test_the_same_prompt_as_a_plain_string_system_message_to_the_template(omni):
    """The definition of fixed: the engine's render is what the model's own template produces when
    handed the system message as a string directly (no mlx-vlm formatting in between)."""
    msgs = [{"role": "system", "content": BOX2_BLOCK}, {"role": "user", "content": "hi"}]
    # The processor carries no template of its own; mlx-vlm's get_chat_template falls through to the
    # tokenizer's (the model's chat_template.jinja), so that is the template to call directly.
    direct = omni[1].tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
    assert render(omni, msgs) == direct


@pytest.mark.parametrize("directive,generation", [("/no_think", "<|im_start|>assistant\n<think></think>"),
                                                  ("/think", "<|im_start|>assistant\n<think>\n")])
def test_thinking_toggles_in_the_system_message_behave_as_before(omni, directive, generation):
    """The template scans system text for /think and /no_think and strips them; the string form
    must toggle (and be sanitised) exactly as the list form did."""
    msgs = [{"role": "system", "content": f"Be brief. {directive}"}, {"role": "user", "content": "hi"}]
    enable = directive == "/no_think"   # start from the opposite, so the directive must flip it
    before, after = assert_only_the_system_block_changed(omni, msgs, "Be brief. ", enable_thinking=enable)
    assert after.endswith(generation) and before.endswith(generation), after[-80:]


# ---------------------------------------------------------------- the replica runs the same engine.py


VIDEO_PART = {"type": "video_url", "video_url": {"url": make_speech_video_fixture().resolve().as_uri()}}


@pytest.mark.parametrize("turn", ["text", "image", "multi_turn", "video_no_system"])
def test_the_replica_render_is_unchanged(replica, turn):
    """The replica (qwen3_5) goes through `_format_list_with_image`, not the patched method, and its
    template renders a system list as its text (render_content), so it never had the repr defect:
    its prompt must be identical with and without engine.py's patches - the video patch included,
    which leaves a single user turn without a system message alone."""
    user = {"text": "What is the capital of Japan?",
            "image": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                      {"type": "text", "text": "What is in this image?"}],
            "multi_turn": "Another one?",
            "video_no_system": [VIDEO_PART, {"type": "text", "text": "What happens?"}]}[turn]
    msgs = [] if turn == "video_no_system" else [{"role": "system", "content": TRIAL_SYSTEM}]
    if turn == "multi_turn":
        msgs += [{"role": "user", "content": "Name a colour."}, {"role": "assistant", "content": "Bleu."}]
    msgs.append({"role": "user", "content": user})

    before, after = render(replica, msgs, patched=False), render(replica, msgs, patched=True)
    assert after == before
    if turn == "video_no_system":
        assert after.count("<|video_pad|>") == 1 and REPR_MARK not in after, after[:300]
    else:
        assert after.startswith(system_block(TRIAL_SYSTEM)) and REPR_MARK not in after, after[:300]


@pytest.mark.parametrize("history", [False, True])
def test_the_replica_video_turn_renders_with_a_system_message(replica, history):
    msgs = [{"role": "system", "content": TRIAL_SYSTEM}]
    if history:
        msgs += [{"role": "user", "content": "Name a colour."}, {"role": "assistant", "content": "Bleu."}]
    msgs.append({"role": "user", "content": [VIDEO_PART, {"type": "text", "text": "What happens?"}]})

    with pytest.raises(Exception, match="System message cannot contain videos"):
        render(replica, msgs, patched=False)
    after = render(replica, msgs, patched=True)
    assert after.startswith(system_block(TRIAL_SYSTEM)) and REPR_MARK not in after, after[:300]
    assert after.count("<|video_pad|>") == 1, after
    # the video sits in the last user turn, right before its text
    assert "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>What happens?<|im_end|>" in after, after
    if history:
        assert "<|im_start|>user\nName a colour.<|im_end|>" in after, after


def _replica_video_body(history, **extra):
    msgs = [{"role": "system", "content": TRIAL_SYSTEM}]
    if history:
        msgs += [{"role": "user", "content": "Name a colour."}, {"role": "assistant", "content": "Bleu."}]
    msgs.append({"role": "user", "content": [VIDEO_PART, {"type": "text", "text": "What is shown in this video?"}]})
    return {"model": adapter.SERVED_NAME, "max_tokens": 64, "chunking": "off", "messages": msgs, **extra}


@pytest.mark.parametrize("history", [False, True])
def test_the_replica_video_turn_never_carries_a_soundtrack(replica, fake_model, monkeypatch, history):
    on, why = adapter._resolve_video_audio(None, str(REPLICA_MODEL_DIR))
    assert (on, why) == (False, "auto: model_type qwen3_5 takes no audio")

    # the defect: the body the replica adapter sent before the fix, soundtrack attached
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", True)
    sent_before = _normalize(_replica_video_body(history))
    user = sent_before["messages"][-1]["content"]
    assert [p.get("type") for p in user].count("input_audio") == 1, user
    with pytest.raises(TemplateError, match="Unexpected item type in content"):
        render(replica, sent_before["messages"])

    # the fix: the switch as `auto` resolves it for this model, a request asking for audio included
    monkeypatch.setattr(adapter, "VIDEO_AUDIO_ENABLED", on)
    for extra in ({}, {"video_audio": "on"}):
        sent = _normalize(_replica_video_body(history, **extra))
        user = sent["messages"][-1]["content"]
        assert [p.get("type") for p in user] == ["video_url", "text"], user
        after = render(replica, sent["messages"])
        assert after.startswith(system_block(TRIAL_SYSTEM)) and after.count("<|video_pad|>") == 1, after[:400]
        assert ("<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>What is shown in this video?<|im_end|>"
                in after), after

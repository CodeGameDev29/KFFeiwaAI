"""An undecodable client image is a 400 from the adapter, not an engine 500 (box3/adapter/main.py,
"client images decode before the engine sees them").


In-process only: the engine model name is pinned in the adapter's state and the engine client is replaced, so no
port is touched. The engine-side check runs mlx-vlm's real `load_image` on the same bytes (no model, no service), so
"undecodable" here means what the engine would fail on.
"""
import asyncio
import base64
import io
import random
import struct
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test


def _png(w, h, noisy=False):
    if noisy:
        rnd = random.Random(1)
        im = Image.frombytes("RGB", (w, h), bytes(rnd.randrange(256) for _ in range(w * h * 3)))
    else:
        im = Image.new("RGB", (w, h), (10, 200, 30))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def _uri(raw, mime="image/png"):
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


GOOD = _uri(_png(2, 2))
TRUNCATED = _uri(_png(64, 64, noisy=True)[:400])


def _broken_chunk_png():
    """A PNG whose IDAT length is halved, so the reader meets a non-chunk: the live error class."""
    big = _png(64, 64, noisy=True)
    i = big.find(b"IDAT")
    n = struct.unpack(">I", big[i - 4:i])[0]
    return big[:i - 4] + struct.pack(">I", n // 2) + big[i:]


BROKEN_CHUNK = _uri(_broken_chunk_png())


class _Req:
    def __init__(self, body):
        self._body = body
        self.headers = {}

    async def json(self):
        return self._body


class _EngineReply:
    status_code = 200

    def json(self):
        return {"id": "x", "created": 1, "model": "m", "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch):
    """No live engine: its model name is pinned and every POST is recorded and answered 200."""
    state, jobs = dict(adapter._state), dict(adapter._jobs)
    monkeypatch.setitem(adapter._state, "engine_model", "/fake/model")
    sent = []

    async def post(url, json=None, **kw):
        sent.append(json)
        return _EngineReply()

    async def no_send(*a, **kw):
        raise AssertionError("the engine was called")

    monkeypatch.setattr(adapter._client, "post", post)
    monkeypatch.setattr(adapter._client, "send", no_send)
    yield sent
    adapter._state.clear(); adapter._state.update(state)
    adapter._jobs.clear(); adapter._jobs.update(jobs)
    if adapter._sem._value != adapter.MAX_INFLIGHT:
        adapter._sem = asyncio.Semaphore(adapter.MAX_INFLIGHT)


def _body(*images, part_type="image_url"):
    content = [{"type": "text", "text": "describe these"}]
    for url in images:
        content.append({"type": "image_url", "image_url": {"url": url}} if part_type == "image_url"
                       else {"type": "input_image", "image_url": url})
    return {"model": adapter.SERVED_NAME, "messages": [{"role": "user", "content": content}], "max_tokens": 16}


def _normalize(body):
    return asyncio.run(adapter._normalize_body(body, []))


# ------------------------------------------------------------------ the bytes: engine and adapter agree


@pytest.mark.parametrize("uri", [TRUNCATED, BROKEN_CHUNK, _uri(b"notapng")], ids=["truncated", "broken-chunk", "garbage"])
def test_the_engine_loader_fails_on_these_bytes(uri):
    load_image = pytest.importorskip("mlx_vlm.utils").load_image
    with pytest.raises(Exception):
        load_image(uri)


def test_the_broken_chunk_fixture_is_the_measured_error_class():
    load_image = pytest.importorskip("mlx_vlm.utils").load_image
    with pytest.raises(SyntaxError, match="broken PNG file"):
        load_image(BROKEN_CHUNK)


def test_the_engine_loader_opens_the_good_png():
    load_image = pytest.importorskip("mlx_vlm.utils").load_image
    assert load_image(GOOD).size == (2, 2)


# ------------------------------------------------------------------ _normalize_body


@pytest.mark.parametrize("uri,why", [(TRUNCATED, "OSError"), (BROKEN_CHUNK, "SyntaxError: broken PNG file"),
                                     (_uri(b"notapng"), "UnidentifiedImageError")],
                         ids=["truncated", "broken-chunk", "garbage"])
def test_undecodable_png_is_a_media_error_naming_the_image(uri, why):
    with pytest.raises(adapter.MediaError) as e:
        _normalize(_body(GOOD, uri))
    msg = str(e.value)
    assert "image attachment 2 (message 0, part 2)" in msg, msg
    assert why in msg, msg


def test_input_image_parts_are_checked_too():
    with pytest.raises(adapter.MediaError, match="image attachment 1"):
        _normalize(_body(TRUNCATED, part_type="input_image"))


def test_bad_base64_and_non_image_data_uris_are_media_errors():
    with pytest.raises(adapter.MediaError, match="bad base64"):
        _normalize(_body("data:image/png;base64,AAAAA"))
    with pytest.raises(adapter.MediaError, match="data:image/"):
        _normalize(_body(_uri(_png(2, 2), mime="application/octet-stream")))


def test_valid_png_passes_through_unchanged():
    body = _body(GOOD, GOOD, part_type="image_url")
    out = _normalize(body)
    assert out["messages"][0]["content"][1:] == body["messages"][0]["content"][1:]
    assert out["messages"][0]["content"][1]["image_url"]["url"] == GOOD
    out = _normalize(_body(GOOD, part_type="input_image"))
    assert out["messages"][0]["content"][1] == {"type": "input_image", "image_url": GOOD}


def test_http_urls_and_non_user_turns_are_left_to_the_engine(monkeypatch):
    def no_open(*a, **kw):
        raise AssertionError("decoded an image the adapter should not touch")

    monkeypatch.setattr(adapter.Image, "open", no_open)
    body = _body("https://example.invalid/a.png")
    body["messages"].insert(0, {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": TRUNCATED}}]})
    out = _normalize(body)   # no fetch, no decode, no error
    assert out["messages"][1]["content"][1]["image_url"]["url"] == "https://example.invalid/a.png"


# ------------------------------------------------------------------ the request path: 400, no engine call


def test_request_with_a_broken_png_is_a_400_and_the_engine_is_not_called(fake_engine):
    with pytest.raises(adapter.HTTPException) as e:
        asyncio.run(adapter.chat_completions(_Req(_body(BROKEN_CHUNK))))
    assert e.value.status_code == 400
    assert "image attachment 1" in str(e.value.detail) and "broken PNG file" in str(e.value.detail)
    assert fake_engine == []


def test_request_with_a_good_png_reaches_the_engine_unchanged(fake_engine):
    resp = asyncio.run(adapter.chat_completions(_Req(_body(GOOD))))
    assert resp.status_code == 200
    assert len(fake_engine) == 1
    assert fake_engine[0]["messages"][-1]["content"][-1] == {"type": "image_url", "image_url": {"url": GOOD}}

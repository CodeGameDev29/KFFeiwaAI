"""OpenAI-compatible adapter (port 8189): the surface the gateway registers.

The served ids are the five general lanes, in the adapter's listing order: `image`
(Qwen-Image-2.1), the three LoRA-backed SDXL lanes (image-sdxl-fast, image-logo,
image-icons) and `video` (Wan 2.2 TI2V-5B). The LoRA-backed three were added with
the work-output LoRA set; they are part of the served surface, so they are tested
like the base models rather than trusted.
"""
import base64

import pytest

from conftest import http_json, http_status, record_measurement

# Every model the gateway may route to, in the adapter's listing order.
KEPT_MODELS = ["image", "image-sdxl-fast", "image-logo", "image-icons", "video"]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _png_size(raw):
    """(width, height) from a PNG's IHDR chunk, which always comes first."""
    assert raw[:8] == PNG_MAGIC and raw[12:16] == b"IHDR", "not a PNG with a leading IHDR"
    return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")

# Trigger tokens the adapter appends server-side so gateway callers never have to
# know them. If injection regresses, generation still "works" but silently stops
# looking like a logo/icon — which no image-bytes assertion would catch.
TRIGGERS = {"image-logo": "LogoRedAF", "image-icons": "icredm"}


def test_adapter_health(adapter):
    # Offline (tests.inproc_adapter) the worker's COMFY_URL is a dead port: "down"
    # and a degraded status are the healthy answer there, "up" / "ok" on a live box.
    h = http_json(f"{adapter}/health")
    assert h["status"] in ("ok", "degraded"), h
    assert h["comfyui"] in ("up", "down"), h


def test_adapter_lists_models(adapter):
    models = http_json(f"{adapter}/v1/models")
    ids = [m["id"] for m in models["data"]]
    assert sorted(ids) == sorted(KEPT_MODELS), f"adapter serves {ids}, not {KEPT_MODELS}"


def test_adapter_sdxl_lanes_described_by_checkpoint(adapter):
    # The listing must name each lane's base model.
    rows = {m["id"]: m for m in http_json(f"{adapter}/v1/models")["data"]}
    for name, ckpt in (("image-sdxl-fast", "RealVisXL V5.0"),
                       ("image-logo", "LogoRedmond"),
                       ("image-icons", "IconsRedmond"),
                       ("image", "Qwen-Image-2.1")):
        assert ckpt in rows[name]["description"], (
            f"{name} description does not name {ckpt}: {rows[name]['description']!r}")


@pytest.mark.gpu
def test_adapter_openai_images_endpoint(adapter):
    import time
    t0 = time.time()
    resp = http_json(
        f"{adapter}/v1/images/generations",
        {"model": "image", "prompt": "a lighthouse on a cliff at dusk",
         "size": "1024x1024", "response_format": "b64_json"},
        timeout=600,
    )
    elapsed = time.time() - t0
    assert resp["data"], "no image in response"
    raw = base64.b64decode(resp["data"][0]["b64_json"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "payload is not a PNG"
    assert len(raw) > 50_000, f"suspiciously small image ({len(raw)} bytes)"
    record_measurement("adapter_e2e_1024_seconds", round(elapsed, 1))


@pytest.mark.gpu
@pytest.mark.parametrize("model", ["image-sdxl-fast", "image-logo", "image-icons", "video"])
def test_adapter_generates_for_every_model(adapter, model):
    # test_adapter_openai_images_endpoint covers `image`; this covers the rest of
    # the served surface, including all three LoRA stacks and the video lane.
    import time
    t0 = time.time()
    body = {"model": model, "prompt": "a red fox sitting on a mossy stone",
            "size": "1024x1024", "response_format": "b64_json"}
    if model == "video":
        body.pop("size")                        # the video lane takes its presets only
    resp = http_json(f"{adapter}/v1/images/generations", body, timeout=600)
    elapsed = time.time() - t0
    assert resp["data"], f"{model}: no image in response"
    raw = base64.b64decode(resp["data"][0]["b64_json"])
    if model == "video":
        assert raw[4:8] == b"ftyp", "payload is not an MP4"
    else:
        assert raw[:8] == PNG_MAGIC, f"{model}: payload is not a PNG"
    assert len(raw) > 50_000, f"{model}: suspiciously small render ({len(raw)} bytes)"
    record_measurement(f"adapter_{model.replace('-', '_')}_seconds", round(elapsed, 1))


@pytest.mark.gpu
@pytest.mark.parametrize("model,trigger", sorted(TRIGGERS.items()))
def test_adapter_injects_lora_trigger_words(adapter, comfy, model, trigger):
    # Submit a prompt containing a unique marker, then find the graph ComfyUI
    # actually executed and confirm the adapter appended the trigger token.
    marker = f"zzmarker{model.replace('-', '')}"
    http_json(
        f"{adapter}/v1/images/generations",
        {"model": model, "prompt": marker, "size": "512x512",
         "response_format": "b64_json"},
        timeout=600,
    )
    history = http_json(f"{comfy}/history?max_items=20")
    prompts = []
    for entry in history.values():
        # history entries are [number, prompt_id, graph, extra_data, outputs]
        graph = entry.get("prompt", [])
        graph = graph[2] if len(graph) > 2 and isinstance(graph[2], dict) else {}
        for node in graph.values():
            text = node.get("inputs", {}).get("text")
            if isinstance(text, str) and marker in text:
                prompts.append(text)
    assert prompts, f"no executed graph carried the {model} marker {marker!r}"
    assert any(trigger in p for p in prompts), (
        f"{model} ran without its trigger {trigger!r}; prompts seen: {prompts}"
    )


@pytest.mark.gpu
def test_adapter_rejects_bad_size(adapter):
    import urllib.error
    with pytest.raises(urllib.error.HTTPError) as e:
        http_json(f"{adapter}/v1/images/generations",
                  {"model": "image", "prompt": "x", "size": "9999x9999"})
    assert e.value.code == 400


@pytest.mark.gpu
def test_adapter_unknown_model_404(adapter):
    import urllib.error
    with pytest.raises(urllib.error.HTTPError) as e:
        http_json(f"{adapter}/v1/images/generations",
                  {"model": "no-such-model", "prompt": "x"})
    assert e.value.code == 404

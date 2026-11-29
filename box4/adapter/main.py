"""Box 4 generation adapter — OpenAI-compatible facade over ComfyUI.

The Box 2 LiteLLM gateway registers `image` -> http://box4:8189/v1 and speaks
the OpenAI images API; this adapter translates to ComfyUI workflow submissions
on localhost:8188.

Lanes (MODELS): `image` (Qwen-Image-2.1 int8 DiT), `image-sdxl-fast`
(RealVisXL V5.0 + Lightning 8-step LoRA), `image-logo` and `image-icons` (SDXL + the
lane's LoRA; the LoRA trigger tokens are appended server-side, MODELS `prompt_suffix`)
and `video` (Wan 2.2 TI2V-5B, text to video). `video` is served in two shapes - the
same blocking POST /v1/images/generations with model=video, whose data[0].b64_json is
MP4 bytes, and the async OpenAI Videos shape on /v1/videos; both share one render path.



Run: uvicorn main:app --host 0.0.0.0 --port 8189   (box4/scripts/run_adapter.ps1)
"""
import base64
import binascii
import copy
import hashlib
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional, Union

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator

try:                                   # ComfyUI's venv has psutil; never hard-depend on it
    import psutil
except ImportError:                    # pragma: no cover - fallback path
    psutil = None

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / "workflows"
GENERATION_TIMEOUT_S = int(os.environ.get("GENERATION_TIMEOUT_S", "600"))
MAX_DIM = 2048

SEED_MAX = 2**32 - 1
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
REF_MAX_BYTES = 8 * 1024 * 1024                        # on the DECODED bytes
REF_MAX_B64_CHARS = 4 * -(-REF_MAX_BYTES // 3)         # the padded base64 length of that
REF_DATA_URL_PREFIX = "data:image/png;base64,"
# The adapter uploads a reference through ComfyUI's HTTP API but deletes it from disk
# itself (ComfyUI has no delete route), so it needs ComfyUI's input folder on THIS machine.
# The ComfyUI install lives OUTSIDE the repo, beside the checkout (the same location the
# tests' COMFY_DIR default expects).
_COMFY_INSTALL = Path(__file__).resolve().parents[2].parent / "ComfyUI"
COMFY_INPUT_DIR = Path(os.environ.get("COMFY_INPUT_DIR", str(_COMFY_INSTALL / "input")))
REF_SUBFOLDER = "feiwa-ref"
# Every 5 minutes. The env override exists so a short-lived helper instance can prove the
# periodic pass in seconds rather than minutes.
REF_SWEEP_INTERVAL_S = int(os.environ.get("REF_SWEEP_INTERVAL_S", "300"))
REF_SWEEP_AGE_S = GENERATION_TIMEOUT_S + 15 * 60
REF_DELETE_RETRY_S = 30        # a delete ComfyUI's worker blocks is retried this long
# `reference_strength` is accepted on every id but only tunes an SDXL img2img reference
# graph - no kept lane has one, so a value sent is ignored with one log line
# (_reference_strength). The constants and _apply_img2img stay for such a lane.
REFERENCE_STRENGTH_DEFAULT = 0.25
REFERENCE_STRENGTH_RANGE = (0.1, 0.9)                  # inclusive
REF_BATCH_NODE = "13"          # RepeatLatentBatch, added to an img2img graph only when n > 1

# ---------------------------------------------------------------- video contract
#
# Wan 2.2 TI2V-5B renders at a handful of shapes only, and the two the platform
# advertises are fixed presets rather than a free WxH: the model is trained at
# these, and a silently-mapped size would hand the caller a clip that is not what
# they asked for. Anything else is a 400 that names both presets.
VIDEO_FPS = 24
VIDEO_DEFAULT_SIZE = "640x384"
IMAGE_DEFAULT_SIZE = "1024x1024"
VIDEO_PRESETS = {"640x384": 33, "1280x704": 121}      # size -> frames at 24 fps
# Wan's latent packing wants 4k+1 frames; 121 is the ceiling measured on this box
# (1280x704x121f = 163 s), 5 the smallest clip the sampler produces.
VIDEO_MIN_FRAMES, VIDEO_MAX_FRAMES = 5, 121
VIDEO_TIMEOUT_S = int(os.environ.get("VIDEO_TIMEOUT_S", "600"))
VIDEO_JOB_TTL_S = int(os.environ.get("VIDEO_JOB_TTL_S", "3600"))
VIDEO_UNLOAD_AFTER_CLIP = os.environ.get("VIDEO_UNLOAD_AFTER_CLIP", "1") == "1"
VIDEO_LATENT_CLASS = "Wan22ImageToVideoLatent"        # how /health tells video from image
VIDEO_GRAPH_CLASSES = {VIDEO_LATENT_CLASS}


def _env_choice(name, choices):
    """The env knob `name`, one of `choices` (choices[0] when unset or blank); else refuse."""
    value = os.environ.get(name, choices[0]).strip() or choices[0]
    if value not in choices:
        raise RuntimeError(f"{name} must be one of {choices}, got {value!r}")
    return value


# model name -> (workflow file, node ids for prompt/size/seed/sampler)
# prompt_suffix: LoRA trigger tokens appended server-side so gateway callers
# don't need to know them.
MODELS = {
    "image": {
        "workflow": "qwen_image21_t2i.json",
        "prompt_node": "4", "latent_node": "6", "sampler_node": "7",
        "reference_workflow": "qwen_image21_reference.json", "reference_node": "10",
        # Qwen-Image-2.1 LoRAs touch the DiT only: LoraLoaderModelOnly, `strength_clip` a 400.
        "lora_model_only": True,
        # Qwen-Image-2.1 renders at multiples of 32 (the stock card's note):
        # the request size is floored to 32 on this lane (832x1216, 1024x1024 are unchanged).
        "size_multiple": 32,
        "description": "Qwen-Image-2.1 default image model",
    },
    "image-sdxl-fast": {
        "workflow": "sdxl_lightning_t2i.json",
        "prompt_node": "2", "latent_node": "4", "sampler_node": "5",
        "description": "RealVisXL V5.0 + Lightning 8-step LoRA — fast drafts",
    },
    "image-logo": {
        "workflow": "sdxl_logo_t2i.json",
        "prompt_node": "2", "latent_node": "4", "sampler_node": "5",
        "prompt_suffix": ", LogoRedAF, logo",
        "description": "SDXL + LogoRedmond V2 LoRA — logo design",
    },
    "image-icons": {
        "workflow": "sdxl_icons_t2i.json",
        "prompt_node": "2", "latent_node": "4", "sampler_node": "5",
        "prompt_suffix": ", icredm",
        "description": "SDXL + IconsRedmond LoRA — app/product icons",
    },
    "video": {
        "workflow": "wan22_5b_t2v.json",
        "kind": "video",
        "prompt_node": "5", "latent_node": "7", "sampler_node": "8",
        "video_node": "10", "save_node": "11",
        "description": (
            "Wan 2.2 TI2V-5B — text to video, MP4. Blocking: POST /v1/images/generations "
            "with model=video (data[0].b64_json is MP4, not PNG). Async: POST /v1/videos. "
            "size 640x384 (33 frames, the default) or 1280x704 (121 frames), 24 fps."
        ),
    },
}


def _spec(model):
    """The MODELS row of an id (every request's `model` is a public id)."""
    return MODELS[model]


@asynccontextmanager
async def _lifespan(_app):
    threading.Thread(target=_reference_sweep_loop, name="feiwa-ref-sweep", daemon=True).start()
    # The loras folder's sha256 cache fills in the background, so the first /v1/models after a
    # restart does not hash ~10 GB on the caller's time (see "per-request LoRAs").
    _lora_warm_async()
    yield


app = FastAPI(title="box4-generation-adapter", lifespan=_lifespan)


class ImageRequest(BaseModel):
    # pydantic's default extra='ignore' is load-bearing: LiteLLM and Open WebUI both
    # add fields of their own, and an unknown key must never turn into a 400.
    model: str = "image"
    prompt: str
    n: int = 1
    # None, not "1024x1024": the default depends on the model (images 1024x1024,
    # video 640x384), so it cannot be a pydantic literal.
    size: Optional[str] = None
    response_format: str = "b64_json"
    # video only; accepted as number or numeric string because gateways stringify.
    frames: Optional[Union[int, float, str]] = None
    seconds: Optional[Union[int, float, str]] = None
    seed: Optional[int] = Field(None, ge=0, le=SEED_MAX)
    reference_image: Optional[str] = None
    # Share of the reference kept - meaningful only on an SDXL img2img reference graph,
    # which no kept lane has, so a value sent is ignored with one log line. `Any`, not
    # float: never pydantic's 422.
    reference_strength: Optional[Any] = None
    # Per-request LoRAs. `Any`, not a typed list: a wrong shape is the contract's 400
    # `loras_invalid` from _validate_loras, never pydantic's 422.
    loras: Optional[Any] = None


class VideoRequest(BaseModel):
    model: str = "video"
    prompt: str
    size: Optional[str] = None
    frames: Optional[Union[int, float, str]] = None
    seconds: Optional[Union[int, float, str]] = None
    seed: Optional[int] = Field(None, ge=0, le=SEED_MAX)
    # On `video` a reference_image is an unknown key, ignored and never decoded.
    reference_image: Optional[str] = None
    # As on ImageRequest. JSON bodies only: Box 2 measured that LiteLLM forwards async
    # /v1/videos as multipart form data with a list of objects flattened into
    # `loras[][name]`-style fields; this endpoint reads JSON and that path is unmeasured.
    loras: Optional[Any] = None


def _comfy(path, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"{COMFY_URL}{path}", data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _comfy_raw(path, timeout=30):
    with urllib.request.urlopen(f"{COMFY_URL}{path}", timeout=timeout) as r:
        return r.read()


def _comfy_post_no_body(path, payload, timeout=20):
    """POST where the answer is not JSON. /free answers 200 with an EMPTY body, so
    parsing it as JSON raises 'Expecting value: line 1 column 1' and the unload
    looks like a failure when it actually worked."""
    req = urllib.request.Request(
        f"{COMFY_URL}{path}", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status


def _fail(status, detail):
    """Log one line and RETURN the HTTPException to raise (`raise _fail(...)`).

    Every failure the adapter hands a caller was invisible in box4\\logs\\adapter.log:
    uvicorn's access line records the status code and nothing about why. ASCII only --
    adapter.log is written in the console code page (see _unload_after_clip).
    """
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} fail {status}: {detail}"
    print(line.encode("ascii", "replace").decode("ascii"), flush=True)
    return HTTPException(status, detail)


def _log(msg):
    """One timestamped ASCII line in adapter.log (the same shape _fail writes)."""
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line.encode("ascii", "replace").decode("ascii"), flush=True)


# ADAPTER_REQUEST_LOG  on (default) | off. On: every POST /v1/images/generations and POST
# /v1/videos writes ONE line through _log when it answers (success or failure, pydantic's 422
# included), and an async /v1/videos job one more line when it ends (completed or failed):
#
#   <ts> request req=<kind> lane=<model> size=<s> seed=<n|-> seed_out=<n|-> ref=<yes|no>
#        ref_strength=<v|-> loras=<a,b|-> extra=<k,v|-> prompt_len=<n|-> prompt_sha=<hex8|->
#        secs=<s.s> outcome=<ok|http<status>|error:<ExceptionClass>>
#
#   req   image | video-blocking (`video` on /v1/images/generations) |
#         video-async-submit | video-async-done
#   size  WxH as put in the graph, WxHx<frames>f for a clip, - when not resolved before the answer
#   seed_out  the seed echoed back (- on a failure: nothing is echoed)
#   ref_strength  the value as sent with reference_image; - when no reference_image was sent
#   loras     the `loras` names as sent
#   extra     top-level body keys the request model does not declare - still IGNORED, the models
#             keep extra='ignore'
#   secs      from the endpoint's entry (async done: from the submit's entry) to the answer
#   outcome   async done: ok | http502 (ComfyUI error / not an MP4) | http504 (timeout) |
#             http<n> / error:<Class> from the exception that failed the job
# Never the prompt text, an image or a secret: the prompt is its length and the first 8 hex of
# its sha256; every value is cut to [A-Za-z0-9._:+/'@-] and a fixed length. Every step is in a
# try/except, so a logging failure never changes a response; graphs are not touched.
REQUEST_LOG = _env_choice("ADAPTER_REQUEST_LOG", ("on", "off"))
REQUEST_LOG_FIELDS = ("req", "lane", "size", "seed", "seed_out", "ref", "ref_strength", "loras",
                      "extra", "prompt_len", "prompt_sha", "secs", "outcome")
REQUEST_LOG_PATHS = {"/v1/images/generations": "image", "/v1/videos": "video-async-submit"}
_RL_UNSAFE = re.compile(r"[^A-Za-z0-9._:+/'@-]")


def _rl_tok(value, limit=64):
    """One value as a log token: no spaces, `=`, `,` or non-ASCII; '-' when empty."""
    if value is None:
        return "-"
    return _RL_UNSAFE.sub("_", str(value))[:limit] or "-"


def _rl_lora_names(items, prefix=""):
    if items in (None, "", []):
        return []
    if not isinstance(items, list):
        return [f"{prefix}?"]
    out = []
    for it in items:
        if isinstance(it, str):
            name = it
        elif isinstance(it, dict) and "name" in it:
            name = it["name"]
        else:
            name = "?"
        out.append(prefix + _rl_tok(name, 48))
    return out


def _rl_extra(body, model_cls):
    """The undeclared top-level body keys, in sorted order (still ignored by the models)."""
    if not isinstance(body, dict):
        return "-"
    names = [_rl_tok(key, 32) for key in sorted(set(body) - set(model_cls.model_fields))]
    return ",".join(names[:20]) or "-"


def _rl_record(kind, body, model_cls, t0, default_model):
    """The request's fields from the raw JSON body (what was sent, whether or not it validated)."""
    body = body if isinstance(body, dict) else {}
    prompt = body.get("prompt")
    loras = _rl_lora_names(body.get("loras"))
    is_text = isinstance(prompt, str)
    return {
        "t0": t0, "req": kind, "lane": body.get("model", default_model), "size": None,
        "seed": body.get("seed"), "seed_out": None,
        "ref": "yes" if body.get("reference_image") is not None else "no",
        "ref_strength": body.get("reference_strength") if body.get("reference_image") is not None else None,
        "loras": ",".join(loras[:10]) or "-",
        "extra": _rl_extra(body, model_cls),
        "prompt_len": len(prompt) if is_text else None,
        "prompt_sha": hashlib.sha256(prompt.encode("utf-8", "replace")).hexdigest()[:8]
        if is_text else None,
    }


def _rl_start(kind, ctx, model_cls, default_model):
    """A new record, or None when the valve is off or anything goes wrong."""
    if REQUEST_LOG != "on":
        return None
    try:
        return _rl_record(kind, ctx.get("body"), model_cls, ctx.get("t0") or time.time(),
                          default_model)
    except Exception:                                 # noqa: BLE001 - logging never fails a request
        return None


def _rl_set(rec, **fields):
    if rec is not None:
        rec.update(fields)


def _rl_outcome(exc):
    if exc is None:
        return "ok"
    if isinstance(exc, HTTPException):
        return f"http{exc.status_code}"
    return f"error:{type(exc).__name__}"


def _rl_emit(rec, outcome):
    """Write the record's one line. Never raises."""
    if rec is None:
        return
    try:
        rec = dict(rec, secs=f"{time.time() - rec['t0']:.1f}", outcome=outcome)
        widths = {"lane": 32, "seed": 24, "seed_out": 24, "ref_strength": 24, "loras": 400,
                  "extra": 400, "size": 24, "outcome": 64}
        parts = []
        for k in REQUEST_LOG_FIELDS:
            v = rec.get(k)
            if k in ("loras", "extra"):                 # already tokens, joined by ","
                v = str(v or "-")[:widths[k]]
            else:
                v = _rl_tok(v, widths.get(k, 64))
            parts.append(f"{k}={v}")
        _log("request " + " ".join(parts))
    except Exception:                                 # noqa: BLE001
        pass


def _rl_seed_echo(out):
    try:
        if "data" in out:
            return out["data"][0].get("seed")
        return out.get("seed")
    except Exception:                                 # noqa: BLE001
        return None


async def _rl_context(request: Request):
    """Endpoint dependency: the entry time and the raw JSON body (FastAPI has already read and
    cached it). Never raises; reads nothing when the valve is off."""
    ctx = {"t0": time.time(), "body": None}
    if REQUEST_LOG == "on":
        try:
            ctx["body"] = await request.json()
        except Exception:                             # noqa: BLE001
            pass
        try:
            request.state.reqlog_t0 = ctx["t0"]
        except Exception:                             # noqa: BLE001
            pass
    return ctx


# ---------------------------------------------------------------- queue + memory

def _queue_snapshot():
    """(running, pending, running_graphs) or None when /queue cannot be read.

    None is deliberately not the same as an empty queue: nothing is ever freed on
    the strength of a queue we failed to read.
    """
    try:
        q = _comfy("/queue", timeout=10)
    except (OSError, ValueError):
        return None
    running = q.get("queue_running") or []
    pending = q.get("queue_pending") or []
    graphs = [e[2] for e in running if isinstance(e, list) and len(e) > 2 and isinstance(e[2], dict)]
    return len(running), len(pending), graphs


def _ram_free_gb():
    """Free system RAM, the same metric Box 2 reads off ComfyUI's /system_stats.

    ComfyUI's `system.ram_free` is psutil.virtual_memory().available (its
    comfy/system_memory.py), which on Windows is GlobalMemoryStatusEx's
    ullAvailPhys — free + zero + standby — and equals WMI's FreePhysicalMemory.
    """
    if psutil is not None:
        return psutil.virtual_memory().available / (1024 ** 3)
    try:
        return _comfy("/system_stats", timeout=10)["system"]["ram_free"] / (1024 ** 3)
    except (OSError, ValueError, KeyError):
        return None


def _vram_used_gb():
    try:
        dev = next(d for d in _comfy("/system_stats", timeout=10).get("devices", [])
                   if "cuda" in d.get("type", "").lower())
    except (OSError, ValueError, KeyError, StopIteration):
        return None
    return (dev["vram_total"] - dev["vram_free"]) / (1024 ** 3)


def _fmt(v):
    return "?" if v is None else f"{v:.2f}"


def _unload_after_clip(tag):
    """POST /free once a clip is done and nothing else is queued.

    ComfyUI 0.34's /free only SETS A FLAG (server.py ~1192): the prompt worker
    wakes, runs unload_all_models() + gc.collect() + soft_empty_cache(), so the
    memory comes back a few seconds later — hence the 8 s wait before measuring,
    the same interval box4/scripts/watchdog.ps1 uses.
    """
    if not VIDEO_UNLOAD_AFTER_CLIP:
        return
    snap = _queue_snapshot()
    if snap is None or snap[0] + snap[1] != 0:      # unknown, or work still in flight
        return
    ram_before, vram_before = _ram_free_gb(), _vram_used_gb()
    snap = _queue_snapshot()                        # race guard, immediately before the POST
    if snap is None or snap[0] + snap[1] != 0:
        return
    try:
        _comfy_post_no_body("/free", {"unload_models": True, "free_memory": True})
    except (OSError, ValueError) as e:
        # ASCII only: adapter.log is written in the console code page, and a non-ASCII
        # character here comes back as a replacement glyph for anything that greps it.
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} video-unload {tag}: POST /free failed - {e}",
              flush=True)
        return
    time.sleep(8)
    print(
        f"{time.strftime('%Y-%m-%dT%H:%M:%S')} video-unload {tag}: queue empty, freed model cache "
        f"(ram_free {_fmt(ram_before)} -> {_fmt(_ram_free_gb())} GB, "
        f"vram_used {_fmt(vram_before)} -> {_fmt(_vram_used_gb())} GB)",
        flush=True,
    )


def _unload_async(tag):
    """Free in the background: the caller's clip must not wait 8 s on the measurement."""
    threading.Thread(target=_unload_after_clip, args=(tag,), daemon=True).start()


# ---------------------------------------------------------------- health / models

@app.get("/health")
def health():
    # `status` must reflect whether this adapter can actually serve a generation, not
    # merely that the process is running — a literal "ok" here makes every downstream
    # check tautological, which is exactly what the watchdog was doing before.
    # `cuda` distinguishes the case that matters: ComfyUI answering HTTP with a dead
    # GPU (e.g. a driver replaced underneath it) still fails every request.
    comfy_state, cuda = "down", False
    try:
        stats = _comfy("/system_stats", timeout=5)
        comfy_state = "up"
        cuda = any("cuda" in d.get("type", "").lower() for d in stats.get("devices", []))
    except (OSError, ValueError, KeyError):
        pass
    # ComfyUI has ONE worker, so what it is busy with decides how long a caller waits.
    # Callers (and the watchdog) get to see it rather than infer it from a timeout.
    queue, busy_with = {"running": None, "pending": None}, None
    snap = _queue_snapshot()
    if snap is not None:
        running, pending, graphs = snap
        queue = {"running": running, "pending": pending}
        if running:
            classes = {n.get("class_type") for g in graphs for n in g.values()}
            busy_with = "video" if classes & VIDEO_GRAPH_CLASSES else "image"
    return {
        "status": "ok" if (comfy_state == "up" and cuda) else "degraded",
        "comfyui": comfy_state,
        "cuda": cuda,
        "queue": queue,
        "busy_with": busy_with,
    }


def _video_contract():
    return {
        "shapes": {
            "blocking": {
                "endpoint": "POST /v1/images/generations",
                "request": {"model": "video", "prompt": "<text>",
                            "size": f"{VIDEO_DEFAULT_SIZE} | 1280x704 (optional)",
                            "n": 1, "response_format": "b64_json",
                            "frames": "optional", "seconds": "optional"},
                "response": ("data[0].b64_json is MP4 bytes (video/mp4), NOT a PNG; "
                             "data[0] also carries mime_type, filename, size, frames, fps, "
                             "seconds, render_seconds, queue_wait_seconds, seed"),
                "timeout_seconds": VIDEO_TIMEOUT_S,
                "note": ("the shape Box 2's gateway registers as mode=image_generation; "
                         "a 1280x704 clip renders in ~163 s, so the caller's timeout must "
                         "be >= 600 to cover a clip queued behind another clip"),
            },
            "async": {
                "create": "POST /v1/videos -> 202 {id, status:'queued', ...}",
                "poll": "GET /v1/videos/{id} -> status queued|in_progress|completed|failed",
                "content": "GET /v1/videos/{id}/content -> video/mp4 (404 until completed)",
                "list": "GET /v1/videos",
                "job_ttl_seconds": VIDEO_JOB_TTL_S,
                "note": ("progress is 0|50|100 — ComfyUI exposes no finer progress over HTTP. "
                         "The MP4 stays in ComfyUI's output folder after the job record expires."),
            },
        },
        "presets": {
            size: {"frames": frames, "fps": VIDEO_FPS,
                   "seconds": round(frames / VIDEO_FPS, 2),
                   "default": size == VIDEO_DEFAULT_SIZE}
            for size, frames in VIDEO_PRESETS.items()
        },
        "optional_fields": {
            "frames": (f"int, rounded to the nearest 4k+1 and clamped to "
                       f"[{VIDEO_MIN_FRAMES}, {VIDEO_MAX_FRAMES}]; wins over `seconds`"),
            "seconds": (f"number or numeric string; frames = nearest 4k+1 to "
                        f"round(seconds*{VIDEO_FPS}), clamped to "
                        f"[{VIDEO_MIN_FRAMES}, {VIDEO_MAX_FRAMES}]"),
            "seed": (f"int, 0 <= seed <= {SEED_MAX} (else 422); absent = a random one. "
                     "The seed used is reported on the item and on the async job"),
        },
        "constraints": {
            "n": "must be 1 (one clip per request)",
            "size": f"exactly one of {sorted(VIDEO_PRESETS)} — any other size is a 400, never remapped",
            "concurrency": ("the adapter QUEUES: ComfyUI has one worker, requests serialize, "
                            "nothing is ever refused and no Retry-After is sent. Every video "
                            "response reports queue_wait_seconds."),
            "unload_after_clip": VIDEO_UNLOAD_AFTER_CLIP,
        },
    }


@app.get("/v1/models")
def list_models():
    rows = []
    index = _lora_scan()                        # one folder scan for every row's `loras` block
    for name, spec in MODELS.items():
        row = {"id": name, "object": "model", "owned_by": "box4",
               "description": spec["description"]}
        if spec.get("kind") == "video":
            row["contract"] = _video_contract()
        row["loras"] = _lora_listing(name, index)
        rows.append(row)
    if any(e["sha256"] is None for e in index.values()):
        _lora_warm_async()                      # listed as null now, filled in the background
    return {"object": "list", "data": rows, "request_log": REQUEST_LOG}


# ---------------------------------------------------------------- request shaping

def _parse_size(size):
    try:
        w, h = (int(v) for v in size.lower().split("x"))
    except ValueError:
        raise _fail(400, f"size must be WxH, got {size!r}")
    if not (256 <= w <= MAX_DIM and 256 <= h <= MAX_DIM):
        raise _fail(400, f"size out of range 256-{MAX_DIM}: {size}")
    return (w // 16) * 16, (h // 16) * 16


def _number(field, value):
    try:
        return float(value)
    except (TypeError, ValueError):
        raise _fail(400, f"{field} must be a number, got {value!r}")


def _clamp_frames(n, lo=VIDEO_MIN_FRAMES, hi=VIDEO_MAX_FRAMES):
    """Nearest 4k+1 frame count inside [lo, hi] (`video`'s bounds unless told otherwise)."""
    n = int(round((float(n) - 1) / 4.0)) * 4 + 1
    return max(lo, min(hi, n))


def _video_shape(size, frames, seconds):
    """(width, height, frame_count, canonical_size) for a video request."""
    key = (size or VIDEO_DEFAULT_SIZE).lower().replace(" ", "")
    if key not in VIDEO_PRESETS:
        raise _fail(400, (
            f"video size must be one of {sorted(VIDEO_PRESETS)} "
            f"({VIDEO_DEFAULT_SIZE} = {VIDEO_PRESETS[VIDEO_DEFAULT_SIZE]} frames, the default; "
            f"1280x704 = {VIDEO_PRESETS['1280x704']} frames) — got {size!r}. "
            "Sizes are never remapped silently."
        ))
    count = VIDEO_PRESETS[key]
    if frames is not None:                      # explicit frames wins over seconds
        count = _clamp_frames(_number("frames", frames))
    elif seconds is not None:
        count = _clamp_frames(round(_number("seconds", seconds) * VIDEO_FPS))
    w, h = (int(v) for v in key.split("x"))
    return w, h, count, key


def _build_workflow(model, prompt, width, height, batch=1, frames=None, seed=None,
                    reference=None, loras=None, reference_strength=None, reference_size=None):
    """The API-format graph for one request.

    """
    spec = _spec(model)
    name = spec["reference_workflow"] if reference is not None else spec["workflow"]
    wf = copy.deepcopy(json.loads((WORKFLOWS_DIR / name).read_text()))
    _set_prompt_text(wf[spec["prompt_node"]]["inputs"], prompt + spec.get("prompt_suffix", ""))
    latent = {"width": width, "height": height, "batch_size": batch}
    if frames is not None:
        latent["length"] = frames
    wf[spec["latent_node"]]["inputs"].update(latent)
    wf[spec["sampler_node"]]["inputs"]["seed"] = random.randrange(2**32) if seed is None else seed
    if reference is not None:
        wf[spec["reference_node"]]["inputs"]["image"] = reference
    if spec.get("kind") == "video":
        wf[spec["video_node"]]["inputs"]["fps"] = float(VIDEO_FPS)
    if loras:
        _apply_single_loras(wf, spec, loras,
                            model_only=spec.get("kind") == "video" or bool(spec.get("lora_model_only")))
    return wf


def _set_prompt_text(inputs, text):
    inputs["text" if "text" in inputs or "prompt" not in inputs else "prompt"] = text


def _png_size(raw):
    """(width, height) from a PNG's IHDR (the first chunk, bytes 16-24), or None."""
    if raw is None or len(raw) < 24 or raw[12:16] != b"IHDR":
        return None
    w, h = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
    return (w, h) if w > 0 and h > 0 else None

def _seed_of(model, wf):
    """The seed a built graph will sample with - what every response item reports."""
    return wf[MODELS[model]["sampler_node"]]["inputs"]["seed"]


def _load_graph(name):
    # utf-8 explicitly: Python's default here is the console code page, and a graph carrying
    # the Wan template's (Chinese) negative prompt would not survive it. The file is ASCII
    # (json \u escapes) besides, so any reader of it agrees.
    return json.loads((WORKFLOWS_DIR / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- per-request LoRAs
#
# Request. `loras` on POST /v1/images/generations and POST /v1/videos, every id:
#   image lanes (every `image*` id; LoraLoader, model + clip; `image` on Qwen-Image-2.1:
#   LoraLoaderModelOnly, {name, strength} only, strength_clip a 400):
#       [{"name": "<stem>", "strength": 0.8, "strength_clip": 0.4}, ...]       <= LORA_MAX_IMAGE
#   `video` (Wan 2.2 TI2V-5B, one stage; LoraLoaderModelOnly):
#       [{"name": "<stem>", "strength": 0.8}]; strength_clip is a 400           <= LORA_MAX_VIDEO
#   `name` is a file stem in LORAS_DIR (a trailing .safetensors is tolerated); `strength` and
#   `strength_clip` are numbers in LORA_STRENGTH_RANGE; `strength` defaults to 1.0
#   (ComfyUI's own default), `strength_clip` to `strength`. Absent, null or [] builds
#   the lane's shipped graph byte for byte.
#
# Refusals - technical only, every one before anything is queued (no job record on /v1/videos);
# the detail is "<code>: <message>":
#   400 loras_invalid          not a list / an entry not an object / an unknown key / more than
#                              the lane's max / a stem twice / a strength that is not a number /
#                              a field the lane does not take (strength_clip on a video lane or
#                              on `image`)
#   400 lora_name_invalid      /, \, .., a drive letter or a control character in a name. Names
#                              are matched against the folder listing, never joined into a path.
#   422 lora_not_found         no such stem (exact match, then a unique case-insensitive one)
#   422 lora_base_mismatch     the file's header family is not the lane's (both are named)
#   422 lora_base_unknown      the header matches no known family, or is not a safetensors header
#                              at all (such files are listed under `unclassified`, never loaded)
#   422 lora_already_in_graph  the lane's own graph already loads that file
#   422 strength_out_of_range  a strength outside LORA_STRENGTH_RANGE
#
# The loader is content-neutral: no keyword list, no name filter, no prompt inspection, and no
# answer depends on what a LoRA depicts. The family is read from the safetensors HEADER (key
# layout and tensor shapes, _family_of_header), never from the name.
#
# Echo: every response item and async record carries `loras_applied` in the normalised form -
# stems, the strengths actually used, sha256 - so seed + echo reproduce a render. One log line
# per applied file (stem + sha256, never the prompt).

LORAS_DIR = Path(os.environ.get("LORAS_DIR", str(_COMFY_INSTALL / "models" / "loras")))
LORA_EXT = ".safetensors"
LORA_STRENGTH_RANGE = (0.0, 1.5)
# The per-request LoRA caps per lane.
LORA_MAX_IMAGE = 4
LORA_MAX_VIDEO = 3
LORA_HEADER_MAX_BYTES = 100 * 1024 * 1024     # real headers here are 0.1-0.5 MB
LORA_HASH_CHUNK = 8 * 1024 * 1024
# An informational label for /v1/models (`role`), read by _lora_listing ONLY - never by
# validation (test_27 L7 checks that with an AST walk): these are the step-distill LoRAs, which
# a caller stacking style LoRAs on a lane probably does not want twice.
LORA_ROLE_HINTS = {
    "sdxl_lightning_4step_lora": "speed",
    "sdxl_lightning_8step_lora": "speed",
}
_LORA_SEPS = "-_. "


def _lora_fail(status, code, message):
    return _fail(status, f"{code}: {message}")


# ---- the folder index, the header family and the sha256 cache
#
# _lora_scan() lists LORAS_DIR (top level, *.safetensors) on every call - one directory read and
# one stat per file, a few ms for the ~25 files here - so a file added or removed shows up at the
# next listing or request with no restart. Each file VERSION, keyed (file name, size, mtime_ns),
# gets its header read once (a few hundred KB) and its sha256 computed once; both live in
# _LORA_CACHE until the size or mtime changes or the file goes. Hashing ~10 GB takes tens of
# seconds, so it never runs on a /v1/models caller's time: the listing reports sha256 null for a
# version not hashed yet (`sha256_pending` counts them) and starts one background thread
# (_lora_warm_async; the adapter's startup starts it too), which fills the cache. A REQUEST that
# applies a file whose hash is not cached yet hashes that one file inline (it needs the sha256 for
# its echo); _LORA_HASHING makes the request and the background thread share one computation.
# `_LORA_STATS` counts header reads and hashes (test_27 L8 proves nothing is recomputed).

_LORA_CACHE = {}               # file name -> entry dict (see _lora_scan)
_LORA_HASHING = {}             # (file, size, mtime_ns) -> threading.Event while being hashed
_LORA_LOCK = threading.Lock()
_LORA_STATS = {"headers_read": 0, "hashes_computed": 0}
_LORA_WARM = {"thread": None}


def _lora_scan():
    """{stem: entry} for every *.safetensors directly in LORAS_DIR. An entry is
    {"file", "stem", "size", "mtime_ns", "family", "detail", "sha256"} - `family` None when the
    header matches no known family (`detail` says why), `sha256` None until hashed."""
    folder = Path(LORAS_DIR)
    try:
        listing = list(os.scandir(folder))
    except OSError:
        return {}
    out, seen = {}, set()
    for de in listing:
        try:
            if not (de.is_file() and de.name.lower().endswith(LORA_EXT)):
                continue
            st = de.stat()
        except OSError:
            continue
        with _LORA_LOCK:
            entry = _LORA_CACHE.get(de.name)
        if entry is None or (entry["size"], entry["mtime_ns"]) != (st.st_size, st.st_mtime_ns):
            family, detail = _lora_header_family(Path(de.path), st.st_size)
            entry = {"file": de.name, "stem": de.name[:-len(LORA_EXT)], "size": st.st_size,
                     "mtime_ns": st.st_mtime_ns, "family": family, "detail": detail,
                     "sha256": None}
            with _LORA_LOCK:
                _LORA_CACHE[de.name] = entry
        seen.add(de.name)
        out[entry["stem"]] = entry
    with _LORA_LOCK:
        for gone in [k for k in _LORA_CACHE if k not in seen]:
            del _LORA_CACHE[gone]
    return out


def _lora_sha256(entry):
    """The file's sha256, computed at most once per (file, size, mtime_ns); None if unreadable."""
    key = (entry["file"], entry["size"], entry["mtime_ns"])
    while True:
        with _LORA_LOCK:
            if entry["sha256"]:
                return entry["sha256"]
            event = _LORA_HASHING.get(key)
            mine = event is None
            if mine:
                event = _LORA_HASHING[key] = threading.Event()
        if not mine:
            event.wait()     # then re-check: done, still running elsewhere, or failed (try it)
            continue
        try:
            path = Path(LORAS_DIR) / entry["file"]
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(LORA_HASH_CHUNK), b""):
                    h.update(chunk)
            st = path.stat()
            if (st.st_size, st.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
                return None                    # changed under us; the next scan re-keys it
            digest = h.hexdigest()
            with _LORA_LOCK:
                entry["sha256"] = digest
                _LORA_STATS["hashes_computed"] += 1
            return digest
        except OSError as e:
            _log(f"lora sha256: could not read {entry['file']} ({type(e).__name__}: {e})")
            return None
        finally:
            with _LORA_LOCK:
                _LORA_HASHING.pop(key, None)
            event.set()


def _lora_warm():
    for entry in list(_lora_scan().values()):
        if entry["sha256"] is None:
            _lora_sha256(entry)


def _lora_warm_async():
    """Start the background hasher unless it is already running."""
    with _LORA_LOCK:
        t = _LORA_WARM["thread"]
        if t is not None and t.is_alive():
            return
        t = _LORA_WARM["thread"] = threading.Thread(target=_lora_warm, name="feiwa-lora-sha256",
                                                    daemon=True)
    t.start()


# ---- family detection: the safetensors header only

_LORA_DOWN_SUFFIXES = (".lora_down.weight", ".lora_A.weight", ".lora.down.weight")
_QWEN21_BLOCK_RE = re.compile(r"(?:^|[._])transformer_blocks[._](\d+)[._](?:attn|img_mlp)[._]")
_QWEN21_ATTN_RE = re.compile(r"[._](?:attn[._]to_[qkv]|img_mlp[._]gate_up)[._]")   # input = hidden
_QWEN21_NOT_MARKERS = re.compile(
    r"txt_mlp|add_[qkv]_proj|img_mod|txt_mod|ff_context|single_blocks|single_transformer_blocks|"
    r"double_blocks")
QWEN21_LORA_WIDTH = 4096
QWEN21_MAX_BLOCKS = 32
_SDXL_UNET_RE = re.compile(
    r"^lora_unet_(input_blocks|output_blocks|middle_block|down_blocks|up_blocks|mid_block)_")
_WAN_BLOCK_RE = re.compile(r"(?:^|[._])blocks[._](\d+)[._](?:self_attn|cross_attn|ffn)")
_WAN_ATTN_Q_RE = re.compile(r"(?:self_attn|cross_attn)[._]q[._]")
_FLUX_DOUBLE_RE = re.compile(r"(?:(?:^|[._])double_blocks[._]|(?:^|\.)transformer_blocks\.)(\d+)[._]")
_FLUX_SINGLE_RE = re.compile(r"(?:^|[._])(?:single_blocks|single_transformer_blocks)[._](\d+)[._]")


def _lora_header_family(path, size):
    """(family or None, detail) from the file's safetensors header."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
            if len(head) < 8:
                return None, "not a safetensors file (shorter than its 8-byte header length)"
            n = int.from_bytes(head, "little")
            if n < 2 or n > LORA_HEADER_MAX_BYTES or n > size - 8:
                return None, f"not a safetensors file (header length {n} for a {size}-byte file)"
            header = json.loads(fh.read(n).decode("utf-8"))
    except (OSError, ValueError) as e:            # UnicodeDecodeError is a ValueError
        return None, f"not a safetensors header ({type(e).__name__})"
    with _LORA_LOCK:
        _LORA_STATS["headers_read"] += 1
    if not isinstance(header, dict):
        return None, "not a safetensors header (not a JSON object)"
    return _family_of_header(header)


def _family_of_header(header):
    tensors = {k: v for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)}
    if not tensors:
        return None, "no tensors in the header"
    keys = list(tensors)

    def in_widths(pattern):
        out = set()
        for k in keys:
            if pattern.search(k) and k.endswith(_LORA_DOWN_SUFFIXES):
                shape = tensors[k].get("shape")
                if isinstance(shape, list) and len(shape) == 2:
                    out.add(shape[1])
        return sorted(out)

    te12 = any(k.startswith(("lora_te1_", "lora_te2_")) for k in keys)
    if te12 or any(_SDXL_UNET_RE.match(k) for k in keys):
        ctx = in_widths(re.compile(r"attn2_to_[kv]"))
        if te12 or 2048 in ctx:
            return "sdxl", f"SDXL UNet/text-encoder LoRA keys (cross-attention width {ctx or '-'})"
        return None, (f"UNet LoRA keys at cross-attention width {ctx or 'unknown'}, not SDXL's "
                      "2048 (SD 1.x/2.x are not served here)")
    blocks = {int(m.group(1)) for m in map(_WAN_BLOCK_RE.search, keys) if m}
    if blocks:
        widths = in_widths(_WAN_ATTN_Q_RE)
        shape = f"Wan transformer-block keys ({max(blocks) + 1} blocks, attention width {widths or 'unknown'})"
        if widths == [5120]:
            return "wan22-i2v-a14b", shape
        if widths == [3072]:
            return "wan22-5b", shape
        return None, f"{shape}: not a served Wan family (A14B is 5120 wide, 5B 3072)"
    qblocks = {int(m.group(1)) for m in map(_QWEN21_BLOCK_RE.search, keys) if m}
    if qblocks and not any(_QWEN21_NOT_MARKERS.search(k) for k in keys):
        widths = in_widths(_QWEN21_ATTN_RE)
        if widths == [QWEN21_LORA_WIDTH] and max(qblocks) + 1 <= QWEN21_MAX_BLOCKS:
            return "qwen-image-2.1", (f"Qwen-Image-2.1 transformer-block keys ({max(qblocks) + 1} "
                                      f"blocks, attention width {QWEN21_LORA_WIDTH})")
    double = {int(m.group(1)) for m in map(_FLUX_DOUBLE_RE.search, keys) if m}
    single = {int(m.group(1)) for m in map(_FLUX_SINGLE_RE.search, keys) if m}
    if double or single:
        nd = max(double) + 1 if double else 0
        ns = max(single) + 1 if single else 0
        shape = f"FLUX-type keys ({nd} double, {ns} single blocks)"
        if nd == 19:
            return "chroma", shape
        if nd == 5:
            return "flux2-klein-4b", shape
        return None, f"{shape}: neither Chroma/FLUX.1 (19 double) nor FLUX.2 klein 4B (5 double)"
    return None, ("no known LoRA key layout (SDXL lora_unet_/lora_te1_/lora_te2_, Wan blocks.N "
                  "self_attn/cross_attn/ffn, FLUX double/single blocks)")


# ---- lanes

def _graph_family(graph):
    """The LoRA family a lane's graph takes, read off its loaders - so a new lane whose graph has
    the SDXL layout (CheckpointLoaderSimple) needs no edit here. MODELS[...]["lora_family"]
    overrides it."""
    classes = {n.get("class_type") for n in graph.values()}
    if "WanImageToVideo" in classes:
        return "wan22-i2v-a14b"
    if VIDEO_LATENT_CLASS in classes:
        return "wan22-5b"
    if "CheckpointLoaderSimple" in classes:
        return "sdxl"
    if "TextEncodeQwenImage21" in classes:
        return "qwen-image-2.1"
    clip_types = {n["inputs"].get("type") for n in graph.values() if n.get("class_type") == "CLIPLoader"}
    if "flux2" in clip_types:
        return "flux2-klein-4b"
    if "chroma" in clip_types:
        return "chroma"
    return None


def _lora_lane(model):
    """(family, kind, max) for one id. kind: "image" (LoraLoader, model + clip) or
    "single" (`video`, and an image id whose MODELS row sets lora_model_only - `image`
    on Qwen-Image-2.1 - one LoraLoaderModelOnly per entry, no strength_clip)."""
    spec = _spec(model)
    family = spec.get("lora_family") or _graph_family(_load_graph(spec["workflow"]))
    if spec.get("kind") == "video":
        return family, "single", LORA_MAX_VIDEO
    if spec.get("lora_model_only"):
        return family, "single", LORA_MAX_IMAGE
    return family, "image", LORA_MAX_IMAGE


def _lane_in_graph(model):
    """Lower-cased file names of the LoRAs the lane's own graph(s) already load."""
    spec = _spec(model)
    names = set()
    for key in ("workflow", "reference_workflow"):
        if key in spec:
            for node in _load_graph(spec[key]).values():
                if "lora_name" in node.get("inputs", {}):
                    names.add(str(node["inputs"]["lora_name"]).lower())
    return names


def _lora_listing(model, index):
    """The `loras` block of one /v1/models row."""
    family, kind, cap = _lora_lane(model)
    in_graph = _lane_in_graph(model)
    fields = {"image": ["name", "strength", "strength_clip"],
              "single": ["name", "strength"]}[kind]
    available, unclassified = [], []
    for stem in sorted(index, key=str.lower):
        e = index[stem]
        if e["family"] is None:
            unclassified.append({"name": stem, "bytes": e["size"], "detail": e["detail"]})
        elif e["family"] == family:
            available.append({"name": stem, "bytes": e["size"], "sha256": e["sha256"],
                              "in_graph": e["file"].lower() in in_graph,
                              "role": LORA_ROLE_HINTS.get(stem)})
    block = {"family": family, "max": cap, "strength_range": list(LORA_STRENGTH_RANGE),
             "fields": fields, "available": available,
             "sha256_pending": sum(1 for a in available if a["sha256"] is None),
             "unclassified": unclassified}
    return block


# ---- validation

def _lora_number(where, key, value):
    """A strength as a float, or the 400. Numeric strings pass (gateways stringify)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise _lora_fail(400, "loras_invalid", f"{where}.{key} must be a number, got {value!r}")
    try:
        f = float(value)
    except ValueError:
        raise _lora_fail(400, "loras_invalid", f"{where}.{key} must be a number, got {value!r}")
    if not math.isfinite(f):
        raise _lora_fail(400, "loras_invalid", f"{where}.{key} must be a finite number")
    return f


def _lora_name(where, key, value):
    """The stem a name asks for, or the 400. Syntax only; the folder decides whether it exists."""
    if not isinstance(value, str) or not value.strip():
        raise _lora_fail(400, "loras_invalid", f"{where}.{key} must be a non-empty string")
    stem = value[:-len(LORA_EXT)] if value.lower().endswith(LORA_EXT) else value
    bad = ("/" in stem or "\\" in stem or ".." in stem or re.match(r"^[A-Za-z]:", stem)
           or any(ord(c) < 32 or ord(c) == 127 for c in stem))
    if bad or not stem:
        raise _lora_fail(400, "lora_name_invalid",
                         f"{where}.{key} {value!r}: a name may not contain /, \\, .., a drive "
                         "letter or a control character")
    return stem


_LORA_KEYS = {
    "image": {"name", "strength", "strength_clip"},
    "single": {"name", "strength"},
}


def _lora_shape(where, entry, kind, model):
    """The 400 checks for one entry. Returns {"names": {key: stem}, "strength", "strength_2"}."""
    if not isinstance(entry, dict):
        raise _lora_fail(400, "loras_invalid", f"{where} must be an object, got {entry!r}")
    allowed = _LORA_KEYS[kind]
    for key in entry:
        if key in allowed:
            continue
        if key == "strength_clip" and _spec(model).get("lora_model_only"):
            why = (f"strength_clip is not valid on {model} (its LoRAs are model-only, "
                   "LoraLoaderModelOnly; the graph has no CLIP LoRA path)")
        elif key == "strength_clip":
            why = "strength_clip is not valid on a video lane (the Wan graph has no CLIP LoRA path)"
        elif key in ("high", "low", "strength_low"):
            why = (f"{key} is a two-stage Wan pair field; {model} takes "
                   + ("{name, strength, strength_clip}" if kind == "image" else "{name, strength}"))
        else:
            why = f"unknown key {key!r}; {model} takes {sorted(allowed)}"
        raise _lora_fail(400, "loras_invalid", f"{where}: {why}")
    if "name" not in entry:
        raise _lora_fail(400, "loras_invalid", f"{where}: needs name")
    names = {"name": _lora_name(where, "name", entry["name"])}
    strength = _lora_number(where, "strength", entry["strength"]) if "strength" in entry else 1.0
    second_key = "strength_clip" if kind == "image" else None
    second = (_lora_number(where, second_key, entry[second_key])
              if second_key and second_key in entry else None)
    return {"names": names, "strength": strength, "second": second, "second_key": second_key}


def _lora_resolve_stem(where, key, stem, index, family, model, in_graph):
    """The index entry for a stem, or the 422 (not found / unknown / mismatch / in graph)."""
    entry = index.get(stem)
    if entry is None:
        matches = [e for s, e in index.items() if s.lower() == stem.lower()]
        entry = matches[0] if len(matches) == 1 else None
    if entry is None:
        raise _lora_fail(422, "lora_not_found",
                         f"{where}.{key}: no LoRA {stem!r} in the loras folder")
    if entry["family"] is None:
        raise _lora_fail(422, "lora_base_unknown",
                         f"{where}.{key}: {entry['stem']!r} has a header no known family matches "
                         f"({entry['detail']}); listed under unclassified, never loaded")
    if entry["family"] != family:
        raise _lora_fail(422, "lora_base_mismatch",
                         f"{where}.{key}: {entry['stem']!r} is a {entry['family']} LoRA by its "
                         f"header; {model} takes {family}")
    if entry["file"].lower() in in_graph:
        raise _lora_fail(422, "lora_already_in_graph",
                         f"{where}.{key}: {entry['stem']!r} is already in {model}'s own graph")
    return entry


def _lora_strength(where, key, value):
    lo, hi = LORA_STRENGTH_RANGE
    if not (lo <= value <= hi):
        raise _lora_fail(422, "strength_out_of_range",
                         f"{where}.{key} {value} is outside [{lo}, {hi}]")


def _lora_lookup(index, stem):
    """The index entry for a stem: exact, then a unique case-insensitive match; else None."""
    entry = index.get(stem)
    if entry is None:
        matches = [e for s, e in index.items() if s.lower() == stem.lower()]
        entry = matches[0] if len(matches) == 1 else None
    return entry


def _validate_loras(model, value, field="loras"):
    """The request's `loras` normalised and resolved against the folder, or the contract's
    400/422 (every 400 is raised before any 422). [] for absent/null/[]. Each item is
    {"name", "file", "strength", "strength_clip" (image lanes only), "sha256"}."""
    if value is None or value == []:
        return []
    family, kind, cap = _lora_lane(model)
    if not isinstance(value, list):
        raise _lora_fail(400, "loras_invalid", f"{field} must be a list of objects")
    if len(value) > cap:
        raise _lora_fail(400, "loras_invalid",
                         f"{field}: {len(value)} entries, {model} takes at most {cap}")
    shaped, seen = [], set()
    for i, entry in enumerate(value):
        where = f"{field}[{i}]"
        s = _lora_shape(where, entry, kind, model)
        for stem in s["names"].values():
            if stem.lower() in seen:
                raise _lora_fail(400, "loras_invalid", f"{where}: {stem!r} is listed twice")
            seen.add(stem.lower())
        shaped.append((where, s))

    index = _lora_scan()
    in_graph = _lane_in_graph(model)
    out, files = [], set()
    for where, s in shaped:
        resolved = {k: _lora_resolve_stem(where, k, stem, index, family, model, in_graph)
                    for k, stem in s["names"].items()}
        for e in resolved.values():
            if e["file"].lower() in files:
                raise _lora_fail(400, "loras_invalid", f"{where}: {e['stem']!r} is listed twice")
            files.add(e["file"].lower())
        second = s["strength"] if s["second"] is None else s["second"]
        _lora_strength(where, "strength", s["strength"])
        if s["second"] is not None:
            _lora_strength(where, s["second_key"], s["second"])
        item = {"name": resolved["name"]["stem"], "file": resolved["name"]["file"],
                "entry": resolved["name"], "strength": s["strength"]}
        if kind == "image":
            item["strength_clip"] = second
        out.append(item)
    # sha256 last, after every refusal: a bad request never waits on a hash.
    for item in out:
        item["sha256"] = _lora_sha256(item.pop("entry"))
    return out


def _loras_echo(loras):
    """The normalised `loras_applied` form (no file names, no internals)."""
    out = []
    for item in loras:
        e = {"name": item["name"], "strength": item["strength"]}
        if "strength_clip" in item:
            e["strength_clip"] = item["strength_clip"]
        e["sha256"] = item["sha256"]
        out.append(e)
    return out


def _log_loras(model, field, loras):
    """One adapter.log line per applied file: stem + sha256, never the prompt."""
    for item in loras:
        _log(f"lora applied on {model} ({field}): {item['name']} sha256 {item['sha256']}")


# ---- graph surgery

def _fresh_ids(wf, n, start=1000):
    ids, i = [], start
    while len(ids) < n:
        if str(i) not in wf:
            ids.append(str(i))
        i += 1
    return ids


def _chain_anchor(wf, node_id, key):
    """Walk input `key` ("model" or "clip") back from `node_id`, past patch nodes
    (ModelSamplingSD3, ModelSamplingAuraFlow, CLIPSetLastLayer, T5TokenizerOptions, ...), to the
    first loader or LoRA node; return that node's output reference. Request LoRAs are inserted
    right after it - after the lane's own LoRAs, before any patch."""
    ref = wf[node_id]["inputs"][key]
    while True:
        node = wf[ref[0]]
        if "Loader" in node["class_type"] or not isinstance(node["inputs"].get(key), list):
            return ref
        ref = node["inputs"][key]


def _rewire(wf, key, old, new):
    for node in wf.values():
        if node["inputs"].get(key) == old:
            node["inputs"][key] = list(new)


def _apply_single_loras(wf, spec, loras, model_only=False):
    """One LoRA node per entry, chained in request order after the lane's own LoRAs.

    Image lanes: a stock LoraLoader (model + clip) per entry. The MODEL chain starts at the
    loader/LoRA output the sampler's model chain leads back to and feeds whatever consumed it (the
    KSampler on SDXL). The CLIP chain starts at the loader/LoRA output the positive encoder's clip
    leads back to and feeds every node that consumed it: on the SDXL lanes that is both text
    encoders; on a lane with a CLIPSetLastLayer between the checkpoint and the encoders (the drawn
    lanes, node "8") the chain goes BEFORE CLIPSetLastLayer - between the checkpoint (or the last
    lane LoRA) and that node - so the clip skip still applies to the LoRA'd CLIP.
    `video` (5B), model_only: a LoraLoaderModelOnly per entry, same model-chain rule. `image`
    (Qwen-Image-2.1, MODELS lora_model_only) the same: the chain goes between UNETLoader 1 and
    QwenImage21Cache 5 (the cache is a patch node _chain_anchor walks past)."""
    m_anchor = _chain_anchor(wf, spec["sampler_node"], "model")
    c_anchor = None if model_only else _chain_anchor(wf, spec["prompt_node"], "clip")
    ids = _fresh_ids(wf, len(loras))
    _rewire(wf, "model", m_anchor, [ids[-1], 0])           # before the new nodes exist
    if c_anchor is not None:
        _rewire(wf, "clip", c_anchor, [ids[-1], 1])
    prev_m, prev_c = m_anchor, c_anchor
    for nid, item in zip(ids, loras):
        if model_only:
            wf[nid] = {"class_type": "LoraLoaderModelOnly",
                       "inputs": {"model": list(prev_m), "lora_name": item["file"],
                                  "strength_model": item["strength"]}}
        else:
            wf[nid] = {"class_type": "LoraLoader",
                       "inputs": {"model": list(prev_m), "clip": list(prev_c),
                                  "lora_name": item["file"], "strength_model": item["strength"],
                                  "strength_clip": item["strength_clip"]}}
            prev_c = [nid, 1]
        prev_m = [nid, 0]
    return wf



def _decode_reference(value):
    """The PNG bytes of a `reference_image`, or a 422 whose detail names the field."""
    s = value.strip()
    if s[:5].lower() == "data:":
        if s[:len(REF_DATA_URL_PREFIX)].lower() != REF_DATA_URL_PREFIX:
            raise _fail(422, "reference_image: a data URL must start with "
                             f"'{REF_DATA_URL_PREFIX}' (got {s[:40]!r})")
        s = s[len(REF_DATA_URL_PREFIX):]
    if len(s) > REF_MAX_B64_CHARS:
        raise _fail(422, f"reference_image: larger than {REF_MAX_BYTES} bytes decoded "
                         f"({len(s)} base64 characters)")
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError) as e:
        raise _fail(422, f"reference_image: not valid base64 ({e})")
    if len(raw) > REF_MAX_BYTES:
        raise _fail(422, f"reference_image: {len(raw)} bytes decoded, the limit is "
                         f"{REF_MAX_BYTES}")
    if not raw.startswith(PNG_MAGIC):
        raise _fail(422, "reference_image: not a PNG (the decoded bytes do not start "
                         "with the PNG signature)")
    return raw


def _multipart(fields, file_field, filename, content, content_type):
    """A multipart/form-data body by hand - the adapter speaks urllib, not requests."""
    boundary = f"feiwa-{uuid.uuid4().hex}"
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in fields.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
                 f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n'.encode())
    parts += [content, f"\r\n--{boundary}--\r\n".encode()]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _upload_reference(raw, name):
    """POST /upload/image -> <ComfyUI input>/feiwa-ref/<name>. Returns LoadImage's name for it.

    `overwrite=true` keeps ComfyUI from renaming the file ("name (1).png"), so the path the
    adapter deletes afterwards is the one it chose before the upload.
    """
    body, ctype = _multipart({"subfolder": REF_SUBFOLDER, "type": "input", "overwrite": "true"},
                             "image", name, raw, "image/png")
    req = urllib.request.Request(f"{COMFY_URL}/upload/image", data=body,
                                 headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            ans = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:           # before URLError: it is a subclass
        try:
            text = e.read().decode("utf-8", errors="replace")[:500]
        except (OSError, ValueError):
            text = "<body unreadable>"
        raise _fail(502, f"ComfyUI rejected the reference upload (HTTP {e.code}): {text}")
    except (urllib.error.URLError, OSError) as e:
        raise _fail(503, f"ComfyUI unavailable: {e}")
    except ValueError as e:
        raise _fail(502, f"ComfyUI /upload/image answered with no JSON: {e}")
    if (ans.get("name"), ans.get("subfolder"), ans.get("type")) != (name, REF_SUBFOLDER, "input"):
        raise _fail(502, f"ComfyUI stored the reference as {ans!r}, not {REF_SUBFOLDER}/{name}")
    return f"{REF_SUBFOLDER}/{name}"


def _delete_reference(path, uploaded):
    try:
        path.unlink()
        return
    except FileNotFoundError:
        if uploaded:
            _log(f"reference cleanup: {path.name} was already gone")
        return
    except Exception as e:                        # noqa: BLE001 - see the docstring
        first = e
    try:
        threading.Thread(target=_retry_delete_reference, args=(path, first),
                         name="feiwa-ref-delete", daemon=True).start()
    except Exception as e:                        # noqa: BLE001 - see the docstring
        _log(f"reference cleanup: could not delete {path.name} ({type(first).__name__}: "
             f"{first}) nor start a retry ({e}); the sweep retries it")


def _retry_delete_reference(path, error):
    t0 = time.time()
    while time.time() - t0 < REF_DELETE_RETRY_S:
        time.sleep(0.5)
        try:
            path.unlink()
        except FileNotFoundError:
            return
        except Exception as e:                    # noqa: BLE001 - keep trying until the deadline
            error = e
            continue
        _log(f"reference cleanup: {path.name} was held open ({type(error).__name__}), "
             f"deleted after {time.time() - t0:.1f}s")
        return
    _log(f"reference cleanup: could not delete {path.name} within {REF_DELETE_RETRY_S}s "
         f"({type(error).__name__}: {error}); the sweep retries it")


# ---------------------------------------------------------------- reference strength
#
# No kept lane has an SDXL img2img reference graph, so `reference_strength` (accepted on
# every id for the request contract) is never acted on: a value sent is ignored with one
# log line, and every image item echoes reference_strength null. _apply_img2img and the
# REFERENCE_STRENGTH_* constants stay for a lane with such a graph.

def _reference_strength(req, spec, use_ref):
    """The effective reference_strength when this request runs an img2img reference graph,
    else None - no kept lane has one, so a value sent is ignored with one log line."""
    value = req.reference_strength
    if value is not None:
        why = ("no reference_image sent" if req.reference_image is None
               else "no img2img reference graph on this id")
        _log(f"reference_strength ignored on {req.model}: {why}")
    return None


def _apply_img2img(wf, spec, batch, strength):
    """Denoise from the strength; n > 1 repeats the encoded reference (see the section above)."""
    strength = REFERENCE_STRENGTH_DEFAULT if strength is None else strength
    sampler = wf[spec["sampler_node"]]["inputs"]
    sampler["denoise"] = round(1.0 - strength, 6)
    if batch > 1:
        wf[REF_BATCH_NODE] = {"class_type": "RepeatLatentBatch",
                              "inputs": {"samples": [spec["reference_latent_node"], 0],
                                         "amount": batch}}
        sampler["latent_image"] = [REF_BATCH_NODE, 0]
    return wf



def _queued_input_names():
    """Basenames of every string input of every running or pending ComfyUI job, or None
    when /queue cannot be read."""
    try:
        q = _comfy("/queue", timeout=10)
    except (OSError, ValueError):
        return None
    names = set()
    for e in (q.get("queue_running") or []) + (q.get("queue_pending") or []):
        if not (isinstance(e, list) and len(e) > 2 and isinstance(e[2], dict)):
            continue
        for node in e[2].values():
            for v in ((node or {}).get("inputs") or {}).values():
                if isinstance(v, str):
                    names.add(v.replace("\\", "/").rsplit("/", 1)[-1])
    return names


def sweep_reference_inputs(now=None, max_age_s=None):
    """Delete <ComfyUI input>/feiwa-ref/ref-*.png older than REF_SWEEP_AGE_S, except files a
    running or pending ComfyUI job names.

    Every uploaded reference is deleted by generate()'s `finally` on every path the adapter
    itself survives: success, /prompt rejected (502), ComfyUI reporting status_str error
    (502), ComfyUI down (503) and the timeout (504) - a file ComfyUI still holds open then
    is retried off the request thread for up to REF_DELETE_RETRY_S (_delete_reference). What
    a `finally` cannot cover is the adapter dying while a job is in flight (a restart, a power
    loss) - and a ComfyUI restart does not empty its input folder - so this sweep runs at
    adapter startup and every REF_SWEEP_INTERVAL_S (5 min) on a daemon thread. Worst-case
    retention is then the job's life (plus at most REF_DELETE_RETRY_S) on paths the adapter
    survives, and REF_SWEEP_AGE_S plus one sweep period on the ones it does not:
    GENERATION_TIMEOUT_S + 15 min + 5 min, ~30 min at the default 600 s.

    Nothing is deleted on the strength of a /queue that could not be read (the rule
    _unload_after_clip keeps): the old files wait for the next pass.
    Returns {"deleted", "in_use", "failed": [names], "young": N, "queue_readable": bool}.
    """
    now = time.time() if now is None else now
    max_age_s = REF_SWEEP_AGE_S if max_age_s is None else max_age_s
    out = {"deleted": [], "in_use": [], "failed": [], "young": 0, "queue_readable": True}
    folder = COMFY_INPUT_DIR / REF_SUBFOLDER
    if not folder.is_dir():
        return out
    old = []
    for path in folder.glob("ref-*.png"):
        try:
            age = now - path.stat().st_mtime
        except OSError:
            continue
        if age > max_age_s:
            old.append(path)
        else:
            out["young"] += 1
    if not old:
        return out
    in_use = _queued_input_names()
    if in_use is None:
        out["queue_readable"] = False
        _log(f"reference sweep: ComfyUI /queue unreadable, {len(old)} old file(s) kept "
             "until the next pass")
        return out
    for path in old:
        if path.name in in_use:
            out["in_use"].append(path.name)
            continue
        try:
            path.unlink()
            out["deleted"].append(path.name)
        except FileNotFoundError:
            pass
        except OSError as e:
            out["failed"].append(path.name)
            _log(f"reference sweep: could not delete {path.name} ({type(e).__name__}: {e})")
    if out["deleted"] or out["in_use"]:
        _log(f"reference sweep: deleted {len(out['deleted'])} file(s) older than "
             f"{max_age_s}s, kept {len(out['in_use'])} a queued job names")
    return out


def _reference_sweep_loop():
    while True:
        try:
            sweep_reference_inputs()
        except Exception as e:                    # noqa: BLE001 - the thread outlives a bad pass
            _log(f"reference sweep: pass failed ({type(e).__name__}: {e})")
        time.sleep(REF_SWEEP_INTERVAL_S)


# ---------------------------------------------------------------- render path

def _submit(wf):
    # HTTPError is a SUBCLASS of URLError, so it must be caught first or a rejected
    # workflow (a 400 from /prompt naming the bad node) is reported as "ComfyUI
    # unavailable" -- the caller retries a node that is answering perfectly well.
    try:
        return _comfy("/prompt", {"prompt": wf})["prompt_id"]
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")[:1000]
        except (OSError, ValueError):
            body = "<body unreadable>"
        raise _fail(502, f"ComfyUI rejected the workflow (HTTP {e.code}): {body}")
    except (urllib.error.URLError, OSError) as e:
        raise _fail(503, f"ComfyUI unavailable: {e}")
    except (KeyError, ValueError) as e:
        raise _fail(502, f"ComfyUI /prompt returned no prompt_id: {e}")


def _status_times(entry):
    """(execution_start, execution_success) epoch ms from a history entry."""
    start = success = None
    for msg in entry.get("status", {}).get("messages", []):
        if not (isinstance(msg, list) and len(msg) == 2 and isinstance(msg[1], dict)):
            continue
        if msg[0] == "execution_start":
            start = msg[1].get("timestamp")
        elif msg[0] == "execution_success":
            success = msg[1].get("timestamp")
    return start, success


def _timings(entry, submitted_at):
    start, success = _status_times(entry)
    queue_wait = round(start / 1000.0 - submitted_at, 2) if start else None
    render = round((success - start) / 1000.0, 2) if (start and success) else None
    return queue_wait, render


def _view_bytes(ref, timeout=180):
    q = urllib.parse.urlencode({
        "filename": ref["filename"],
        "subfolder": ref.get("subfolder", ""),
        "type": ref.get("type", "output"),
    })
    return _comfy_raw(f"/view?{q}", timeout=timeout)


def _video_ref(entry, save_node):
    """The SaveVideo node's file reference. `animated` is a list of bools, not files."""
    refs = list((entry.get("outputs", {}).get(save_node) or {}).get("images") or [])
    if not refs:                                   # workflow edited: scan every output node
        for node in entry.get("outputs", {}).values():
            for key in ("images", "videos", "gifs"):
                refs += [r for r in (node.get(key) or [])
                         if isinstance(r, dict) and str(r.get("filename", "")).endswith(".mp4")]
    refs = [r for r in refs if isinstance(r, dict) and r.get("filename")]
    if not refs:
        raise _fail(502, "workflow completed but produced no video file")
    return refs[0]


def _poll(pid, timeout, on_error):
    """Block until ComfyUI's history has `pid` completed. Returns the history entry."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            entry = _comfy(f"/history/{pid}").get(pid)
        except (OSError, ValueError):
            entry = None      # transport blip: keep polling. An escaping urlopen error
                              # is a 500 with a traceback, not a verdict on the render.
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise on_error(502, f"generation failed: {status.get('messages')}")
            if status.get("completed"):
                return entry
        time.sleep(1.0)
    # The caller is leaving, but ComfyUI's single worker is not: an abandoned job keeps
    # the GPU and delays everyone behind it. Best effort only -- the 504 is owed either way.
    try:
        _comfy_post_no_body("/queue", {"delete": [pid]})     # dequeues it if still pending
        if pid in _running_ids():
            _comfy_post_no_body("/interrupt", {"prompt_id": pid})
    except (OSError, ValueError):
        pass
    raise on_error(504, f"generation exceeded {timeout}s")


# ---------------------------------------------------------------- async video jobs

_JOBS = {}
_JOBS_LOCK = threading.Lock()


def _reap_jobs():
    cutoff = time.time() - VIDEO_JOB_TTL_S
    with _JOBS_LOCK:
        for jid in [j for j, v in _JOBS.items() if v["_touched"] < cutoff]:
            del _JOBS[jid]


def _public_job(job):
    return {k: v for k, v in job.items() if not k.startswith("_")}


def _set(job_id, **fields):
    """Update a job. `_outcome` (not stored) is the request log's outcome of a failed job; the
    first terminal status writes the job's `video-async-done` line (request log)."""
    outcome = fields.pop("_outcome", None)
    done = None
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return
        job.update(fields)
        job["_touched"] = time.time()
        if fields.get("status") in ("completed", "failed") and job.get("_reqlog") is not None:
            done = dict(job.pop("_reqlog"), seed_out=job.get("seed"))
            if fields["status"] == "completed":
                outcome = "ok"
            elif outcome is None:
                outcome = "error:JobFailed"
    if done is not None:
        _rl_emit(done, outcome)


def _watch_job(job_id, pid, submitted_at, tag):
    """Poll ComfyUI for one async job. One thread per job; ComfyUI serializes anyway.
    The after-clip free runs here (already on a background thread)."""
    deadline = time.time() + VIDEO_TIMEOUT_S + VIDEO_JOB_TTL_S
    while time.time() < deadline:
        try:
            entry = _comfy(f"/history/{pid}").get(pid)
        except (OSError, ValueError):
            entry = None
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                _set(job_id, status="failed", progress=0, completed_at=int(time.time()),
                     error={"message": f"generation failed: {status.get('messages')}"},
                     _outcome="http502")
                return
            if status.get("completed"):
                queue_wait, render = _timings(entry, submitted_at)
                try:
                    ref = _video_ref(entry, MODELS["video"]["save_node"])
                    raw = _view_bytes(ref)
                # OSError too: _view_bytes talks HTTP, and an escaping urlopen error on
                # this background thread left the job stuck at in_progress for ever.
                except (HTTPException, OSError) as e:
                    _set(job_id, status="failed", progress=0,
                         completed_at=int(time.time()),
                         error={"message": getattr(e, "detail", str(e))},
                         _outcome=_rl_outcome(e))
                    return
                if raw[4:8] != b"ftyp":
                    _set(job_id, status="failed", progress=0, completed_at=int(time.time()),
                         error={"message": f"output {ref['filename']} is not an MP4"},
                         _outcome="http502")
                    return
                _set(job_id, status="completed", progress=100, completed_at=int(time.time()),
                     render_seconds=render, queue_wait_seconds=queue_wait,
                     filename=ref["filename"], bytes=len(raw), _ref=ref)
                _unload_after_clip(tag)      # already on a background thread
                return
        else:
            # Not in history yet: ComfyUI's own queue says whether this prompt is the
            # one the single worker is on (in_progress) or still behind one (queued).
            running = pid in _running_ids()
            _set(job_id, status="in_progress" if running else "queued",
                 progress=50 if running else 0)
        time.sleep(1.0)
    _set(job_id, status="failed", progress=0, completed_at=int(time.time()),
         error={"message": f"job exceeded {VIDEO_TIMEOUT_S + VIDEO_JOB_TTL_S}s"},
         _outcome="http504")


def _running_ids():
    try:
        q = _comfy("/queue", timeout=10)
    except (OSError, ValueError):
        return set()
    return {e[1] for e in (q.get("queue_running") or [])
            if isinstance(e, list) and len(e) > 1}


# ---------------------------------------------------------------- endpoints

@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    """FastAPI's own 422, unchanged; on the two POST routes the request log's line first."""
    try:
        kind = REQUEST_LOG_PATHS.get(request.url.path)
        if REQUEST_LOG == "on" and request.method == "POST" and kind is not None:
            try:
                body = await request.json()
            except Exception:                         # noqa: BLE001 - malformed JSON
                body = None
            if kind == "image":
                model_cls, default_model = ImageRequest, "image"
                model = body.get("model", "image") if isinstance(body, dict) else None
                if isinstance(model, str) and MODELS.get(model, {}).get("kind") == "video":
                    kind = "video-blocking"
            else:
                model_cls, default_model = VideoRequest, "video"
            t0 = getattr(request.state, "reqlog_t0", None) or time.time()
            _rl_emit(_rl_record(kind, body, model_cls, t0, default_model), "http422")
    except Exception:                                 # noqa: BLE001
        pass
    return await request_validation_exception_handler(request, exc)


def _rl_kind_of(req):
    return "video-blocking" if MODELS.get(req.model, {}).get("kind") == "video" else "image"


@app.post("/v1/images/generations")
def generate(req: ImageRequest, ctx: dict = Depends(_rl_context)):
    rec = _rl_start(_rl_kind_of(req), ctx, ImageRequest, "image")
    try:
        out = _generate(req, rec)
    except BaseException as e:
        _rl_emit(rec, _rl_outcome(e))
        raise
    _rl_set(rec, seed_out=_rl_seed_echo(out))
    _rl_emit(rec, "ok")
    return out


def _generate(req, rec=None):
    if req.model not in MODELS:
        raise _fail(404, f"unknown model {req.model!r}; have {list(MODELS)}")
    if req.response_format != "b64_json":
        raise _fail(400, "only response_format='b64_json' is supported")
    spec = MODELS[req.model]
    loras = _validate_loras(req.model, req.loras)
    is_video = spec.get("kind") == "video"
    ref_raw = None if req.reference_image is None else _decode_reference(req.reference_image)
    use_ref = ref_raw is not None and "reference_workflow" in spec
    strength = _reference_strength(req, spec, use_ref)

    if is_video:
        if req.n != 1:
            raise _fail(400, "n must be 1 for video (one clip per request)")
        w, h, frames, size = _video_shape(req.size, req.frames, req.seconds)
        shape = {"frames": frames}
        _rl_set(rec, size=f"{w}x{h}x{frames}f")
    else:
        if not (1 <= req.n <= 4):
            raise _fail(400, "n must be 1-4")
        w, h = _parse_size(req.size or IMAGE_DEFAULT_SIZE)
        if spec.get("size_multiple"):         # Qwen-Image-2.1 renders at multiples of 32
            m = spec["size_multiple"]
            w, h = (w // m) * m, (h // m) * m
        shape = {"batch": req.n}
    if ref_raw is not None and not use_ref:
        _log(f"reference_image ignored on {req.model}")
    if not is_video:        # request log: the size the graph gets
        _rl_set(rec, size=f"{w}x{h}")

    ref_path, uploaded = None, False
    if use_ref:
        ref_name = f"ref-{uuid.uuid4().hex}.png"
        ref_path = COMFY_INPUT_DIR / REF_SUBFOLDER / ref_name
    try:
        reference = None
        if use_ref:
            reference = _upload_reference(ref_raw, ref_name)
            uploaded = True
        wf = _build_workflow(req.model, req.prompt, w, h, seed=req.seed,
                             reference=reference, loras=loras, **shape)
        seed = _seed_of(req.model, wf)
        _log_loras(req.model, "loras", loras)
        applied = _loras_echo(loras)

        submitted_at = time.time()
        pid = _submit(wf)
        entry = _poll(pid, VIDEO_TIMEOUT_S if is_video else GENERATION_TIMEOUT_S, _fail)

        if is_video:
            ref = _video_ref(entry, spec["save_node"])
            raw = _view_bytes(ref)
            if raw[4:8] != b"ftyp":
                raise _fail(502, f"output {ref['filename']} is not an MP4")
            queue_wait, render = _timings(entry, submitted_at)
            _unload_async(f"blocking {size}x{frames}f")
            return {"created": int(time.time()), "data": [{
                "b64_json": base64.b64encode(raw).decode(),
                "mime_type": "video/mp4",
                "filename": ref["filename"],
                "size": f"{w}x{h}",
                "frames": frames,
                "fps": VIDEO_FPS,
                "seconds": round(frames / VIDEO_FPS, 2),
                "render_seconds": render,
                "queue_wait_seconds": queue_wait,
                "seed": seed,
                "loras_applied": applied,
            }]}

        images = []
        for node in entry["outputs"].values():
            for img in node.get("images", []):
                raw = _view_bytes(img, timeout=60)
                # The video path checks its MP4 box; the image path trusted /view blindly, so
                # a ComfyUI error page or a non-PNG SaveImage would ship as base64 "image".
                if not raw.startswith(PNG_MAGIC):
                    raise _fail(502, f"output {img.get('filename')!r} is not a PNG")
                # n > 1 is one latent batch under ONE seed; every item reports it.
                images.append({"b64_json": base64.b64encode(raw).decode(),
                               "seed": seed, "reference_used": use_ref,
                               "reference_strength": strength,
                               "loras_applied": applied})
        if not images:
            raise _fail(502, "workflow completed but produced no images")
        return {"created": int(time.time()), "data": images}
    finally:
        if ref_path is not None:
            _delete_reference(ref_path, uploaded)


@app.post("/v1/videos", status_code=202)
def create_video(req: VideoRequest, ctx: dict = Depends(_rl_context)):
    rec = _rl_start("video-async-submit", ctx, VideoRequest, "video")
    try:
        out = _create_video(req, rec)
    except BaseException as e:
        _rl_emit(rec, _rl_outcome(e))
        raise
    _rl_set(rec, seed_out=_rl_seed_echo(out))
    _rl_emit(rec, "ok")
    return out


def _create_video(req, rec=None):
    if req.model not in MODELS or MODELS[req.model].get("kind") != "video":
        have = [n for n, s in MODELS.items() if s.get("kind") == "video"]
        raise _fail(404, f"unknown video model {req.model!r}; have {have}")
    w, h, frames, size = _video_shape(req.size, req.frames, req.seconds)
    _rl_set(rec, size=f"{w}x{h}x{frames}f")
    loras = _validate_loras(req.model, req.loras)
    wf = _build_workflow(req.model, req.prompt, w, h, frames=frames, seed=req.seed, loras=loras)
    _log_loras(req.model, "loras", loras)

    _reap_jobs()
    submitted_at = time.time()
    pid = _submit(wf)
    job_id = uuid.uuid4().hex
    job = {
        "id": job_id, "object": "video", "model": req.model, "status": "queued",
        "progress": 0, "created_at": int(submitted_at), "size": f"{w}x{h}",
        "frames": frames, "fps": VIDEO_FPS, "seconds": round(frames / VIDEO_FPS, 2),
        "comfy_prompt_id": pid, "seed": _seed_of(req.model, wf), "error": None,
        "completed_at": None,
        "render_seconds": None, "queue_wait_seconds": None, "filename": None,
        "bytes": None, "_ref": None, "_touched": time.time(),
        "loras_applied": _loras_echo(loras),
    }
    if rec is not None:                           # request log: the job's done line
        job["_reqlog"] = dict(rec, req="video-async-done")
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    threading.Thread(target=_watch_job,
                     args=(job_id, pid, submitted_at, f"async {size}x{frames}f"),
                     daemon=True).start()
    return _public_job(job)


def _job_or_404(video_id):
    _reap_jobs()
    with _JOBS_LOCK:
        job = _JOBS.get(video_id)
    if job is None:
        raise _fail(404, f"no such video job {video_id!r} (jobs expire after "
                         f"{VIDEO_JOB_TTL_S}s; the MP4 stays in ComfyUI's output folder)")
    return job


@app.get("/v1/videos")
def list_videos():
    _reap_jobs()
    with _JOBS_LOCK:
        jobs = [_public_job(j) for j in _JOBS.values()]
    return {"object": "list", "data": sorted(jobs, key=lambda j: j["created_at"])}


@app.get("/v1/videos/{video_id}")
def get_video(video_id: str):
    return _public_job(_job_or_404(video_id))


@app.get("/v1/videos/{video_id}/content")
def get_video_content(video_id: str):
    job = _job_or_404(video_id)
    if job["status"] != "completed":
        raise _fail(404, f"video {video_id} is {job['status']}, not completed")
    try:
        raw = _view_bytes(job["_ref"])
    except OSError as e:
        raise _fail(502, f"ComfyUI would not serve {job['filename']}: {e}")
    return Response(content=raw, media_type="video/mp4", headers={
        "Content-Disposition": f'inline; filename="{job["filename"]}"',
    })

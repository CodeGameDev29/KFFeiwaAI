"""Box 3 omni adapter — the contract endpoint `http://box3:8001/v1`, model `omni`.

Why an adapter (the design review): `mlx_vlm.server` (the engine, bound
to 127.0.0.1:8002) serves the model under its local path, has no served-name
flag, only takes video as a file path or data URI, and is a blocking HTTP call.
The gateway needs the name `omni`, http(s) media URLs, and — for long video
through a tunnel that drops idle connections — a submit-and-poll job shape.
This mirrors the Box 4 image adapter pattern.

Endpoints
  GET  /health                     adapter + engine state, queue depth
  GET  /v1/models                  lists `omni`
  POST /v1/chat/completions        OpenAI chat (text/image/audio/video), streaming ok
  POST /v1/jobs                    same body, returns {id,status}; poll below. At most
                                   OMNI_MAX_QUEUE (16) jobs may be `queued` or `running` at
                                   once; the next submission is refused 503 until one finishes
                                   (finished jobs stay readable for OMNI_JOB_TTL_S)
  GET  /v1/jobs/{id}               {status: queued|running|done|error, result|error}
  GET  /v1/jobs                    recent jobs


Every audio clip leaves here 16 kHz mono PCM at a length that cannot poison the speech encoder
(`_safe_audio_length`, the design review), and no answer that is only "<unk>" markup is
ever returned: one retry at a different clip length, then 502. /health counts `unk_floods`. A
video's extracted soundtrack goes through that same gate, so the length rule covers it too.

Long media is chunked automatically (the design review)
  Audio past OMNI_AUDIO_MAX_SECONDS (399) is cut at the quietest point before every
  OMNI_AUDIO_CHUNK_SECONDS (300); video past OMNI_VIDEO_MAX_SECONDS (120) is cut into
  OMNI_VIDEO_CHUNK_SECONDS (120) segments. Every segment goes through the normal single-request
  path, then the results are stitched. Per-request `chunking` (a Box 3 extension, stripped
  before the engine):
    "auto" (default)  "concat" when the instruction asks for a transcript/captions, else "summarize"
    "concat"          per-segment answers joined under [mm:ss–mm:ss] headers
    "summarize"       per-segment answers, then one text-only call answers the original request
    "off"             no chunking: over-long audio is rejected 400, long video is sampled to 64 frames
  The response adds `chunking: {mode, kind, media_seconds, segments[...], wall_seconds}`; a
  /v1/jobs job reports `progress: {segments_done, segments_total}`. A streamed request is run to
  completion and returned as one SSE delta. One long media part per request. Each video segment
  carries its own slice of the soundtrack, cut at the same boundaries.

What the adapter did with a video's audio is reported back: `media: {video_audio, seconds}` on an
unchunked answer (`attached` | `none` | `omitted_too_long` | `off`), and the same two fields
inside `chunking` for a chunked one. /health counts `video_soundtracks_attached` (null when this
instance sends frames only) and reports `video_audio: "on"|"off"` with `video_audio_reason`.


Second instance: the Box 3 `primary` replica (the design review) runs this same adapter
on :8003 in front of a Qwen3.8-27B engine on 127.0.0.1:8004, configured by environment:
OMNI_MODEL_NAME=primary, OMNI_CHUNKING=0, ADAPTER_MODEL_DESCRIPTION, ENGINE_IDLE_UNLOAD_S.






Run: box3/scripts/run_omni.sh   (uvicorn main:app --host 0.0.0.0 --port 8001)
"""
import asyncio
import base64
import binascii
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from PIL import Image, ImageOps
from fastapi.responses import JSONResponse, StreamingResponse

ENGINE_URL = os.environ.get("ENGINE_URL", "http://127.0.0.1:8002")
ENGINE_MODEL = os.environ.get("OMNI_ENGINE_MODEL")  # what the engine loaded; else read from /health
SERVED_NAME = os.environ.get("OMNI_MODEL_NAME", "omni")
MAX_INFLIGHT = int(os.environ.get("OMNI_MAX_INFLIGHT", "4"))
MAX_QUEUE = int(os.environ.get("OMNI_MAX_QUEUE", "16"))
REQUEST_TIMEOUT_S = float(os.environ.get("OMNI_REQUEST_TIMEOUT_S", "3600"))
MEDIA_MAX_MB = int(os.environ.get("OMNI_MEDIA_MAX_MB", "512"))
DEFAULT_THINKING = os.environ.get("OMNI_DEFAULT_THINKING", "0") == "1"
JOB_TTL_S = int(os.environ.get("OMNI_JOB_TTL_S", "3600"))
MEDIA_TMP = Path(os.environ.get("OMNI_MEDIA_TMP", tempfile.gettempdir())) / "box3-omni"
MEDIA_TMP.mkdir(parents=True, exist_ok=True)
# Context ceiling: the model's rope/position limit (config.json max_position_embeddings).
# The engine does not reject over-limit prompts — it would prefill for a quarter of an
# hour and then time out or emit garbage — so this box enforces its own hard ceiling on
# the text it can count cheaply (the design review). The gateway may set a lower
# policy cap; it must never set a higher one.
MAX_CONTEXT = int(os.environ.get("OMNI_MAX_CONTEXT", "262144"))
MIN_ANSWER_TOKENS = int(os.environ.get("OMNI_MIN_ANSWER_TOKENS", "512"))
# What the engine generates when a request names no max_tokens: mlx-vlm 0.6.17 generate/common.py
# DEFAULT_MAX_TOKENS, reached through server/request_normalization.py:145-149 (get_server_max_tokens; neither
# engine plist sets MLX_VLM_MAX_TOKENS or --max-tokens). RE-READ IT ON ANY mlx-vlm UPGRADE.
ENGINE_DEFAULT_MAX_TOKENS = 2048
CLAMP_HEADER = "X-Feiwa-Max-Tokens-Clamped"
AUDIO_MAX_SECONDS = float(os.environ.get("OMNI_AUDIO_MAX_SECONDS", "399"))
AUDIO_SAMPLE_RATE = 16000      # the encoder's native rate; every clip leaves this adapter at it
MEL_HOP_SAMPLES = 160          # audio.py hop_length: one mel frame per 160 samples (10 ms)
ENCODER_SUBSAMPLE = 8          # processor audio_subsampling_factor: 8 mel frames per encoder frame
AUDIO_PAD_SAMPLES = MEL_HOP_SAMPLES   # 10 ms of silence — one mel frame, the smallest safe step
UNK_TOKEN = "<unk>"
UNK_FLOOD_RATIO = float(os.environ.get("OMNI_UNK_FLOOD_RATIO", "0.9"))
UNK_FLOOD_MIN_REPEATS = 2
# A streamed answer is judged on its first UNK_STREAM_PROBE_CHARS of text, which is held back
# (~12 flood tokens) instead of the whole stream: enough to recognise 2,048 identical tokens,
# short enough that a real answer is delayed by a fraction of a second.
UNK_STREAM_PROBE_CHARS = int(os.environ.get("OMNI_UNK_STREAM_PROBE_CHARS", "60"))
LOOP_GUARD_ENABLED = (os.environ.get("OMNI_LOOP_GUARD") or "1").strip().lower() not in ("0", "off", "false", "no")
LOOP_GUARD_FIELD = "loop_guard"                 # per-request body field (a Box 3 extension), "on" | "off"
LOOP_GUARD_HEADER = "X-Feiwa-Loop-Guard"
LOOP_GUARD_VALUES = ("on", "off")
# Detector (a): an exactly periodic tail - text[-p:] == text[-2p:-p] - in an answer at least this long, for a
# period of at least this many characters (shorter "periods" are ordinary repetition: "Yes. Yes.", a rule line).
LOOP_GUARD_MIN_CHARS = int(os.environ.get("OMNI_LOOP_GUARD_MIN_CHARS", "160"))
LOOP_GUARD_MIN_PERIOD_CHARS = int(os.environ.get("OMNI_LOOP_GUARD_MIN_PERIOD_CHARS", "24"))
LOOP_GUARD_MAX_PERIOD_CHARS = int(os.environ.get("OMNI_LOOP_GUARD_MAX_PERIOD_CHARS", "2048"))
# Detector (b): at least this many sentences of >= LOOP_GUARD_SENTENCE_MIN_CHARS, at most this share of them distinct.
LOOP_GUARD_MIN_SENTENCES = int(os.environ.get("OMNI_LOOP_GUARD_MIN_SENTENCES", "12"))
LOOP_GUARD_MAX_DISTINCT_RATIO = float(os.environ.get("OMNI_LOOP_GUARD_MAX_DISTINCT_RATIO", "0.5"))
LOOP_GUARD_SENTENCE_MIN_CHARS = 20
# The one re-ask: temperature at least this, and mlx-vlm 0.6.17's multiplicative repetition_penalty over a window
# long enough to see a 428-character cycle (its own default window is 20 tokens; request_normalization.py).
LOOP_GUARD_RETRY_TEMPERATURE = float(os.environ.get("OMNI_LOOP_GUARD_RETRY_TEMPERATURE", "0.6"))
LOOP_GUARD_REPETITION_PENALTY = float(os.environ.get("OMNI_LOOP_GUARD_REPETITION_PENALTY", "1.1"))
LOOP_GUARD_REPETITION_CONTEXT = int(os.environ.get("OMNI_LOOP_GUARD_REPETITION_CONTEXT", "256"))
# A stream is re-checked each time its delivered text has grown by this much, and is cut only when its tail is
# THREE equal blocks (a non-stream answer is judged only when it ran to max_tokens, which a stream cannot know until
# its end; three blocks let a chorus sung twice through). A truncation never keeps less than
# LOOP_GUARD_MIN_KEEP_CHARS (it returns the text uncut instead).
LOOP_GUARD_STREAM_CHECK_CHARS = 256
LOOP_GUARD_STREAM_BLOCKS = 3
LOOP_GUARD_MIN_KEEP_CHARS = 40


def _sampling_floors_default(raw: "str | None", served: str) -> bool:
    """The valve's value: an explicit OMNI_SAMPLING_FLOORS wins ("0"/"off"/"false"/"no" off, anything else on);
    unset or blank, the floors are on for `omni` only."""
    if raw is None or not raw.strip():
        return served == "omni"
    return raw.strip().lower() not in ("0", "off", "false", "no")


SAMPLING_FLOORS_ENABLED = _sampling_floors_default(os.environ.get("OMNI_SAMPLING_FLOORS"), SERVED_NAME)
SAMPLING_FLOORS_FIELD = "sampling_floors"       # per-request body field (a Box 3 extension), "on" | "off"
SAMPLING_FLOORS_HEADER = "X-Feiwa-Sampling-Floors"
SAMPLING_FLOORS_VALUES = ("on", "off")
SAMPLING_TEMPERATURE_FLOOR = float(os.environ.get("OMNI_SAMPLING_TEMPERATURE_FLOOR", "0.3"))
SAMPLING_REPETITION_PENALTY = float(os.environ.get("OMNI_SAMPLING_REPETITION_PENALTY", "1.05"))
SAMPLING_REPETITION_CONTEXT = int(os.environ.get("OMNI_SAMPLING_REPETITION_CONTEXT", "256"))
SAMPLING_FIELD = "feiwa_sampling"               # the usage key that echoes what was sent to the engine
AUDIO_MODEL_TYPES = frozenset({"nemotron_h_nano_omni", "nemotronh_nano_omni_reasoning_v3"})


def _resolve_video_audio(env_value: "str | None", engine_model_dir: "str | None") -> "tuple[bool, str]":
    """(soundtracks on?, why) for one adapter instance, from OMNI_VIDEO_AUDIO and the engine model
    directory (OMNI_ENGINE_MODEL). Pure; evaluated once at import, and directly by the tests."""
    v = (env_value or "").strip()
    if v and v.lower() != "auto":
        return v == "1", f"env OMNI_VIDEO_AUDIO={v}"
    if not engine_model_dir:
        return False, "auto: OMNI_ENGINE_MODEL unset, model_type unknown"
    try:
        cfg = json.loads((Path(engine_model_dir) / "config.json").read_text(encoding="utf-8"))
        model_type = str(cfg.get("model_type") or "").strip().lower()
    except (OSError, UnicodeDecodeError, ValueError, AttributeError) as e:
        return False, f"auto: {engine_model_dir}/config.json unreadable ({type(e).__name__})"
    if not model_type:
        return False, f"auto: {engine_model_dir}/config.json has no model_type"
    if model_type in AUDIO_MODEL_TYPES:
        return True, f"auto: model_type {model_type}"
    return False, f"auto: model_type {model_type} takes no audio"


VIDEO_AUDIO_ENABLED, VIDEO_AUDIO_REASON = _resolve_video_audio(os.environ.get("OMNI_VIDEO_AUDIO"), ENGINE_MODEL)
# A slice this short carries no speech and still costs an engine-side encoder pass (and the
# minimum clip the length rule would pad up to), so it is not attached at all.
VIDEO_AUDIO_MIN_SECONDS = float(os.environ.get("OMNI_VIDEO_AUDIO_MIN_SECONDS", "0.05"))
# Long-media chunking (the design review). Off for the primary replica instance.
CHUNKING_ENABLED = os.environ.get("OMNI_CHUNKING", "1") == "1"
AUDIO_CHUNK_SECONDS = float(os.environ.get("OMNI_AUDIO_CHUNK_SECONDS", "300"))
AUDIO_SPLIT_SEARCH_SECONDS = float(os.environ.get("OMNI_AUDIO_SPLIT_SEARCH_SECONDS", "30"))
# The model card's per-request video guidance; past it the 64-frame sampler thins out.
VIDEO_MAX_SECONDS = float(os.environ.get("OMNI_VIDEO_MAX_SECONDS", "120"))
VIDEO_CHUNK_SECONDS = float(os.environ.get("OMNI_VIDEO_CHUNK_SECONDS", "120"))
# A trailing scrap is never worth its own engine call: a 1 s segment of a 121 s clip costs a
# full request (and a full 64-frame sample) to show the model almost nothing, and the stitched
# answer gains a header for it. Anything shorter than this is absorbed into the segment before
# it — for video by extending that segment to the end, for audio by moving the last cut earlier
# (never past the chunk limit, and still onto a quiet point).
VIDEO_MIN_SEGMENT_SECONDS = float(os.environ.get("OMNI_VIDEO_MIN_SEGMENT_SECONDS", "15"))
MAX_CHUNKS = int(os.environ.get("OMNI_MAX_CHUNKS", "60"))
# SSE comment keepalive cadence while a chunked `stream: true` request is running its segments.
# Nothing can be streamed until the last segment is stitched, and a multi-segment
# recording takes minutes: Cloudflare drops an idle tunnel connection at 100 s, and proxies in
# between are stricter still. A `: comment` frame is ignored by every SSE client.
SSE_KEEPALIVE_S = float(os.environ.get("OMNI_SSE_KEEPALIVE_S", "10"))
CHUNK_MODES = ("auto", "off", "concat", "summarize")
assert AUDIO_CHUNK_SECONDS <= AUDIO_MAX_SECONDS, "OMNI_AUDIO_CHUNK_SECONDS must not exceed OMNI_AUDIO_MAX_SECONDS"
# /v1/models identity, so the primary replica instance can describe itself.
OWNED_BY = os.environ.get("ADAPTER_OWNED_BY", "box3")
MODEL_DESCRIPTION = os.environ.get(
    "ADAPTER_MODEL_DESCRIPTION",
    "Nemotron-3-Nano-Omni-30B-A3B (4-bit MLX) — audio, video, image, text understanding")
# Cold standby: unload the engine's weights after this many idle seconds (0 = keep loaded).
# The next request reloads them. The primary replica shares 64 GB with omni, so it can free memory when idle; off by default.
ENGINE_IDLE_UNLOAD_S = float(os.environ.get("ENGINE_IDLE_UNLOAD_S", "0"))
REASONING_EFFORT_OFF = frozenset({"none", "off", "disabled", "false", "0"})
REASONING_EFFORT_MAP = {"minimal": "low", "high": "xhigh", "max": "xhigh"}
REASONING_EFFORT_CLAUSE = re.compile(r"resolved_reasoning_effort\s+not\s+in\s*\(([^)]*)\)")
REASONING_EFFORT_DEFAULT = (os.environ.get("OMNI_REASONING_EFFORT_DEFAULT") or "").strip().lower() or None
REASONING_EFFORT_FORCED = (os.environ.get("OMNI_FORCE_REASONING_EFFORT") or "").strip().lower() or None
# Caller fields that would switch thinking off or cap it in mlx-vlm 0.6.17 (request_normalization.py:51-75,
# 233; anthropic.py:388): `reasoning` wins over `reasoning_effort` there, so a forced turn drops all three.
THINKING_OVERRIDE_FIELDS = ("reasoning", "thinking_budget", "thinking")

# Engine /health probe: 5 s per attempt, retried once after a short pause (see _engine_health).
ENGINE_PROBE_TIMEOUT_S = float(os.environ.get("ENGINE_PROBE_TIMEOUT_S", "5.0"))
ENGINE_PROBE_RETRY_S = float(os.environ.get("ENGINE_PROBE_RETRY_S", "0.25"))
ENGINE_KEEPALIVE_EXPIRY_S = float(os.environ.get("ENGINE_KEEPALIVE_EXPIRY_S", "4.0"))

# Own logger with its own timestamped handler: uvicorn configures only its own loggers, and
# anything else lands on logging's lastResort handler, whose format carries no time — and a probe
# flap is only diagnosable against the engine's access log if the line says when it happened.
# stderr is the daemons' StandardErrorPath (logs/adapter.log, logs/primary-adapter.log).
logger = logging.getLogger("box3.adapter")
if not logger.handlers:
    _log_handler = logging.StreamHandler()
    _log_handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%Y-%m-%dT%H:%M:%S%z"))
    logger.addHandler(_log_handler)
    logger.propagate = False
logger.setLevel(logging.INFO)
logger.info("video soundtracks %s (%s)", "on" if VIDEO_AUDIO_ENABLED else "off", VIDEO_AUDIO_REASON)

app = FastAPI(title="box3-omni-adapter")
_sem = asyncio.Semaphore(MAX_INFLIGHT)
SOURCE_PATH = Path(__file__).resolve()
SOURCE_SHA = hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest()

_state = {"inflight": 0, "queued": 0, "served": 0, "errors": 0, "engine_model": ENGINE_MODEL,
          "engine_peak_memory_gb": None, "engine_peak_memory_gb_max": None,
          "last_request": time.time(), "unloads": 0, "chunked": 0,
          "engine_probe_ms": None, "engine_probe_failures": 0,
          "engine_probe_error": None, "engine_probe_error_at": None,
          "unk_floods": 0, "unk_flood_retries_ok": 0, "video_soundtracks_attached": 0,
          "reasoning_effort_mapped": 0, "reasoning_effort_dropped": 0, "reasoning_effort_forced": 0,
          "max_tokens_clamped": 0,
          "loop_guard_detections": 0, "loop_guard_retries_ok": 0, "loop_guard_truncated": 0,
          "loop_guard_stream_cuts": 0,
          "sampling_floors_temperature": 0, "sampling_floors_penalty": 0, "sampling_floors_overridden": 0}
_jobs: dict[str, dict] = {}
# Set for exactly as long as the idle unloader is posting /unload. `_acquire` waits for it to
# clear before taking a permit, so a request can never reach the engine while its weights are
# being taken out from under it (the unload would otherwise land mid-request and the engine
# would reload 16 GB underneath the caller).
_unloading = asyncio.Event()
# Only the expiry moves: httpx.Limits(keepalive_expiry=...) on its own would leave the other two
# at the constructor's None (an unbounded pool), not at httpx's 100/20, so they are restated.
_client = httpx.AsyncClient(timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=10.0),
                            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20,
                                                keepalive_expiry=ENGINE_KEEPALIVE_EXPIRY_S))


class MediaError(Exception):
    pass


def _wav_duration_seconds(data: bytes) -> float:
    """Duration of a RIFF/WAVE payload, or -1.0 if the stdlib cannot parse it.

    `wave` handles PCM only, so float32, WAVE_FORMAT_EXTENSIBLE and A-law/mu-law files
    come back as -1.0. Those are not rare, and treating "unknown" as "short enough" is how
    an over-length clip would slip past the ceiling — callers must handle -1.0 explicitly.
    """
    import io
    import wave
    try:
        with wave.open(io.BytesIO(data)) as w:
            rate = w.getframerate() or 16000
            return w.getnframes() / float(rate)
    except (wave.Error, EOFError, OSError, ValueError):
        return -1.0


def _duration_via_afinfo(path: Path) -> float:
    """CoreAudio's view of any format it can open; -1.0 if it cannot.

    Also the audio-track detector for video: `afinfo` exits 1 with "AudioFileOpenURL
    failed" and prints no duration for a container CoreAudio finds no readable audio track in,
    which is exactly the "silent video" case — cheap (headers only), and no conversion attempted.


    Blocking (afinfo): coroutines reach it through `_check_audio_duration` / `_video_soundtrack`
    in asyncio.to_thread.
    """
    try:
        out = subprocess.run(["afinfo", str(path)], capture_output=True, text=True,
                             timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return -1.0
    m = re.search(r"estimated duration:\s*([0-9.]+)", out) or re.search(r"^\s*([0-9.]+)\s+sec,", out, re.M)
    return float(m.group(1)) if m else -1.0


def _check_audio_duration(wav_bytes: bytes, path: Path | None = None) -> float:
    """Reject audio past the encoder ceiling. Never silently accept an unknown duration.

    Blocking when it falls through to afinfo: coroutines call it via asyncio.to_thread.
    """
    secs = _wav_duration_seconds(wav_bytes)
    if secs < 0 and path is not None:
        secs = _duration_via_afinfo(path)
    if secs < 0:
        raise MediaError(
            "could not determine the duration of this audio, and the endpoint enforces a "
            f"{AUDIO_MAX_SECONDS:.0f}s ceiling. Re-encode it as 16 kHz mono PCM WAV."
        )
    if secs > AUDIO_MAX_SECONDS:
        raise MediaError(
            f"audio is {secs:.0f}s but one engine call accepts at most {AUDIO_MAX_SECONDS:.0f}s. "
            "The speech encoder caps at 5000 positions (12.5/s = 400 s), despite the model "
            "card's 1 hour. Omit `chunking` (or set it to \"auto\") and this endpoint splits the "
            "recording and combines the results itself."
        )
    return secs


_tokenizer = None


def _count_text_tokens(messages) -> int:
    """Tokens in the textual part of the prompt (media tokens are added by the engine)."""
    global _tokenizer
    if _tokenizer is None:
        model_dir = _state["engine_model"]
        tok_file = Path(model_dir) / "tokenizer.json" if model_dir else None
        if not tok_file or not tok_file.exists():
            return -1
        from tokenizers import Tokenizer
        _tokenizer = Tokenizer.from_file(str(tok_file))
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            n += len(_tokenizer.encode(c, add_special_tokens=False).ids)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "text":
                    n += len(_tokenizer.encode(part.get("text", ""), add_special_tokens=False).ids)
    return n


# ---------------------------------------------------------------- engine


async def _engine_health():
    """The engine's /health, or None. Two attempts, ENGINE_PROBE_TIMEOUT_S each.

    """
    for attempt in (1, 2):
        t0 = time.monotonic()
        try:
            r = await _client.get(f"{ENGINE_URL}/health", timeout=ENGINE_PROBE_TIMEOUT_S)
            body = r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError) as e:
            ms = round((time.monotonic() - t0) * 1000, 1)
            detail = str(e).strip()
            _state["engine_probe_failures"] += 1
            _state["engine_probe_error"] = f"{type(e).__name__}: {detail[:120]}" if detail else type(e).__name__
            _state["engine_probe_error_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            logger.warning("engine health probe attempt %d/2 failed after %.1f ms: %s (%s)",
                           attempt, ms, _state["engine_probe_error"], ENGINE_URL)
            if attempt == 1:
                await asyncio.sleep(ENGINE_PROBE_RETRY_S)
                continue
            return None
        _state["engine_probe_ms"] = round((time.monotonic() - t0) * 1000, 1)
        return body


async def _engine_model():
    if _state["engine_model"]:
        return _state["engine_model"]
    h = await _engine_health()
    if h and h.get("loaded_model"):
        _state["engine_model"] = h["loaded_model"]
        return h["loaded_model"]
    raise HTTPException(503, "engine has no model loaded (is mlx_vlm.server up? box3/scripts/run_omni.sh)")


# ---------------------------------------------------------------- media handling


def _ext_from(url_or_mime: str, default: str) -> str:
    m = re.search(r"\.(mp4|mov|mkv|webm|avi|wav|mp3|m4a|flac|ogg|aac|aiff)(?:\?|$)", url_or_mime, re.I)
    if m:
        return m.group(1).lower()
    m = re.search(r"data:(?:audio|video)/([a-z0-9.+-]+)", url_or_mime, re.I)
    if m:
        return {"mpeg": "mp3", "x-wav": "wav", "wave": "wav", "quicktime": "mov"}.get(m.group(1).lower(), m.group(1).lower())
    return default


async def _fetch_to_file(url: str, kind: str, tmp: list[Path]) -> Path:
    """http(s)/data:/file:// -> local path (temp files tracked in `tmp`)."""
    default_ext = "mp4" if kind == "video" else "wav"
    if url.startswith("data:"):
        head, sep, payload = url.partition(",")
        if not sep or ";base64" not in head:
            raise MediaError(f"{kind} data URI must be base64")
        try:
            raw = base64.b64decode(payload)
        except (ValueError, TypeError, binascii.Error) as e:
            # A truncated upload or a client that forgot the padding used to come back as an
            # unhandled binascii.Error — HTTP 500 and a traceback for what is a bad request.
            raise MediaError(f"{kind} attachment could not be decoded (bad base64): {e}")
        path = MEDIA_TMP / f"{uuid.uuid4().hex}.{_ext_from(head, default_ext)}"
        tmp.append(path)   # tracked BEFORE it is written: a failed write must still be cleaned up
        path.write_bytes(raw)
    elif url.startswith("file://") or url.startswith("/"):
        path = Path(url[7:] if url.startswith("file://") else url)
        if not path.is_file():
            raise MediaError(f"{kind} file not found: {path}")
    elif url.startswith(("http://", "https://")):
        path = MEDIA_TMP / f"{uuid.uuid4().hex}.{_ext_from(url, default_ext)}"
        tmp.append(path)   # tracked before the first byte: a fetch that fails half way leaked it
        size = 0
        try:
            async with _client.stream("GET", url, timeout=120.0) as r:
                if r.status_code != 200:
                    raise MediaError(f"fetching {kind} returned HTTP {r.status_code}")
                with path.open("wb") as f:
                    async for chunk in r.aiter_bytes():
                        size += len(chunk)
                        if size > MEDIA_MAX_MB * 1024 * 1024:
                            raise MediaError(f"{kind} exceeds {MEDIA_MAX_MB} MB")
                        f.write(chunk)
        except httpx.HTTPError as e:
            raise MediaError(f"fetching {kind} failed: {e}")
    else:
        raise MediaError(f"unsupported {kind} reference: {url[:60]}")
    if path.stat().st_size > MEDIA_MAX_MB * 1024 * 1024:
        raise MediaError(f"{kind} exceeds {MEDIA_MAX_MB} MB")
    return path


AFCONVERT_TIMEOUT_S = 600


def _to_wav16k(src: Path, tmp: list[Path]) -> Path:
    """Any CoreAudio-readable format -> 16 kHz mono PCM WAV (the encoder's native rate).

    Blocking (afconvert): every caller is a coroutine and must go through asyncio.to_thread.
    """
    dst = MEDIA_TMP / f"{uuid.uuid4().hex}.wav"
    tmp.append(dst)        # afconvert may leave a partial file behind on failure
    try:
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(src), str(dst)],
                       check=True, capture_output=True, timeout=AFCONVERT_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"audio conversion timed out after {e.timeout:.0f} s")
    except subprocess.CalledProcessError as e:
        # TimeoutExpired.stderr is None when nothing was captured, and CalledProcessError's can
        # be None too — slicing None is a TypeError inside the error path, which is how a bad
        # attachment turns into a 500 with no message.
        raise MediaError(f"audio conversion failed: {(getattr(e, 'stderr', b'') or b'')[:200]}")
    return dst


def _wav_pcm_format(data: bytes) -> tuple[int, int, int, int] | None:
    """(rate, channels, sample width, frames) of an uncompressed PCM RIFF/WAVE payload, else None.

    `wave` opens uncompressed PCM only, so float32, WAVE_FORMAT_EXTENSIBLE and A-law/mu-law come
    back as None — which is the right answer here: those have to go through afconvert.
    """
    import io
    import wave
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getcomptype() != "NONE":
                return None
            return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
    except (wave.Error, EOFError, OSError, ValueError):
        return None


def _is_engine_native_wav(data: bytes) -> bool:
    fmt = _wav_pcm_format(data)
    return bool(fmt and fmt[:3] == (AUDIO_SAMPLE_RATE, 1, 2))


def _mel_frame_masked(n_samples: int) -> bool:
    """True when a clip of `n_samples` 16 kHz samples ends in a MASKED encoder frame — the
    precondition of the <unk> flood (see the AUDIO_PAD_SAMPLES comment and the design review)."""
    return (n_samples // MEL_HOP_SAMPLES) % ENCODER_SUBSAMPLE == 0


def _safe_audio_length(wav: "bytes | Path", extra_pad_samples: int = 0) -> bytes:
    """A 16 kHz mono PCM WAV whose length can never leave a masked encoder frame.

    Appends 10 ms of silence (AUDIO_PAD_SAMPLES) when (n // 160) % 8 == 0, and nothing at all
    otherwise. Idempotent: padding moves n//160 by exactly one, so a second call finds nothing
    to do. `extra_pad_samples` is the <unk>-flood retry's lever — it adds that much on top and
    then re-asserts the rule, so the retry always reaches the engine at a length that differs
    from the first attempt's AND is outside the masked class.

    """
    import io
    import wave
    data = wav.read_bytes() if isinstance(wav, (Path, str)) else wav
    fmt = _wav_pcm_format(data)
    if fmt is None or fmt[:3] != (AUDIO_SAMPLE_RATE, 1, 2):
        raise MediaError(
            "internal: _safe_audio_length expects 16 kHz mono 16-bit PCM WAV and got "
            f"{fmt!r}; every clip must pass through _to_wav16k first."
        )
    n = fmt[3]
    pad = AUDIO_PAD_SAMPLES if _mel_frame_masked(n) else 0
    if extra_pad_samples:
        pad += extra_pad_samples
        while _mel_frame_masked(n + pad):
            pad += AUDIO_PAD_SAMPLES
    if pad <= 0:
        return data
    with wave.open(io.BytesIO(data)) as r:
        frames = r.readframes(n)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(AUDIO_SAMPLE_RATE)
        w.writeframes(frames + b"\x00\x00" * pad)
    return buf.getvalue()


class AudioPrep:
    """Per-request audio state threaded through normalisation.

    In: `extra_pad`, the extra samples the <unk>-flood retry asks for. Out: `sample_counts`,
    the 16 kHz sample count of every clip as it actually left for the engine — what the 502
    names, and what the WARNING logs, so a new failing length becomes visible; and, for a
    request carrying video, what was done with its soundtrack: `video_audio` is None
    when the request has no video at all, else one of VIDEO_AUDIO_STATES, and
    `video_audio_seconds` is the soundtrack's duration (attached or omitted). Not audio, but
    per-request all the same: `max_tokens_clamped`, the ceiling's clamp when there was one;
    `loop_guard_enabled`, whether the loop guard runs for this request, and `loop_guard`, its report
    when it acted (None otherwise); `sampling`, the sampling floors' report of what went to the engine (`_sampling_report`; None until the body is normalised).
    """

    __slots__ = ("extra_pad", "sample_counts", "video_audio", "video_audio_seconds", "max_tokens_clamped",
                 "loop_guard_enabled", "loop_guard", "sampling")

    def __init__(self, extra_pad: int = 0):
        self.extra_pad = extra_pad
        self.sample_counts: list[int] = []
        self.video_audio: str | None = None
        self.video_audio_seconds: float = 0.0
        self.max_tokens_clamped: dict | None = None
        self.loop_guard_enabled: bool = LOOP_GUARD_ENABLED
        self.loop_guard: dict | None = None
        self.sampling: dict | None = None


async def _engine_audio_part(data: bytes | None, src: Path | None, tmp: list[Path],
                             prep: "AudioPrep | None") -> dict:
    """The one gate every audio clip passes through on its way to the engine.

    16 kHz mono 16-bit PCM or it goes through afconvert (the rule in `_safe_audio_length` is
    stated in the 16 kHz domain, and anything else is resampled inside the engine); duration
    checked against the encoder ceiling; length made safe; handed over as base64 `input_audio`.
    """
    if data is None:
        data = await asyncio.to_thread(src.read_bytes)
    if not _is_engine_native_wav(data):
        if src is None:
            src = MEDIA_TMP / f"{uuid.uuid4().hex}.wav"
            tmp.append(src)   # tracked BEFORE the write, like every other temp file here
            await asyncio.to_thread(src.write_bytes, data)
        src = await asyncio.to_thread(_to_wav16k, src, tmp)
        data = await asyncio.to_thread(src.read_bytes)
    await asyncio.to_thread(_check_audio_duration, data, src)
    data = await asyncio.to_thread(_safe_audio_length, data, prep.extra_pad if prep else 0)
    if prep is not None:
        fmt = _wav_pcm_format(data)
        prep.sample_counts.append(fmt[3] if fmt else -1)
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": "wav"}}


# ---------------------------------------------------------------- a video's soundtrack

# What the adapter did with a video's audio, reported on the response. The ORDER is the
# precedence when one request carries several videos: one soundtrack attached is the headline,
# then one skipped for length, then a video that simply has no audio track.
VIDEO_AUDIO_STATES = ("attached", "omitted_too_long", "none", "off")
# The part types a caller may send a video as; all of them are normalised to "video_url".
VIDEO_PART_TYPES = ("video_url", "input_video", "video")
VIDEO_AUDIO_NOTE = ("The images above are the frames of one video, in order, and the audio above is "
                    "that video's soundtrack, recorded at the same time. If the question below is about "
                    "the video as a whole, answer in two parts: first what is seen in the frames, then "
                    "what is heard in the soundtrack.")
VIDEO_AUDIO_OMITTED_NOTE = ("The images above are the frames of one video, in order. Its soundtrack was "
                            f"not included because it is longer than {AUDIO_MAX_SECONDS:.0f} s, the speech "
                            "encoder's ceiling: answer from the frames alone, and say so if the question "
                            "below needs the sound.")


def _video_audio_enabled(body: dict) -> bool:
    """The per-request opt-out. Default: the instance's VIDEO_AUDIO_ENABLED; `"video_audio": "off"`
    restores frames-only, and "on" never turns soundtracks on where the instance has them off (the
    replica: frames only, never a 400)."""
    v = body.get("video_audio")
    if v is None:
        return VIDEO_AUDIO_ENABLED
    if isinstance(v, bool):
        return v and VIDEO_AUDIO_ENABLED
    s = str(v).strip().lower()
    if s in ("on", "1", "true", "auto"):
        return VIDEO_AUDIO_ENABLED
    if s in ("off", "0", "false"):
        return False
    raise HTTPException(400, f'video_audio must be "on" or "off", got {body.get("video_audio")!r}')


def _file_uri_path(url: str) -> Path | None:
    """The local path behind a file:// URI (`Path.as_uri()` percent-encodes), else None."""
    if not isinstance(url, str) or not url.startswith("file://"):
        return None
    from urllib.parse import unquote, urlparse
    return Path(unquote(urlparse(url).path))


def _video_soundtrack(path: Path, tmp: list[Path]) -> tuple[Path | None, float]:
    """(16 kHz mono WAV of the video's audio track, seconds), or (None, -1.0).

    `afinfo` first: it opens the container's audio track alone and costs milliseconds, and it is
    how a silent video is recognised before any conversion is attempted. A container CoreAudio
    cannot decode is logged and treated as silent — a soundtrack this endpoint cannot read must
    never turn a video request that works today into a 400.

    Blocking (afinfo + afconvert): callers are coroutines and use asyncio.to_thread.
    """
    secs = _duration_via_afinfo(path)
    if secs <= 0:
        return None, -1.0
    try:
        wav = _to_wav16k(path, tmp)
    except MediaError as e:
        logger.warning("video soundtrack: %s reports %.1f s of audio but conversion failed (%s); "
                       "sending the frames alone", path.name, secs, e)
        return None, -1.0
    return wav, _wav_file_seconds(wav)


def _slice_wav(path: Path, start: float, end: float, tmp: list[Path]) -> Path | None:
    """[start, end) of a 16 kHz mono PCM WAV as its own file; None when that range holds no audio.

    Used to give every video segment of a chunked request its own slice of the soundtrack, cut
    at exactly the boundaries the video was cut at — never whatever the video cutter happened to
    leave in the segment file.

    Blocking (wave): callers are coroutines and use asyncio.to_thread.
    """
    import wave
    with wave.open(str(path)) as r:
        rate, n = r.getframerate(), r.getnframes()
        a = max(int(round(start * rate)), 0)
        b = min(int(round(end * rate)), n)
        if b - a < max(int(VIDEO_AUDIO_MIN_SECONDS * rate), 1):
            return None
        r.setpos(a)
        frames = r.readframes(b - a)
    dst = MEDIA_TMP / f"{uuid.uuid4().hex}.wav"
    tmp.append(dst)        # tracked BEFORE the write, like every other temp file here
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(frames)
    return dst


def _has_audio_part(content) -> bool:
    return any(isinstance(p, dict) and p.get("type") in ("input_audio", "audio_url")
               for p in (content if isinstance(content, list) else []))


def _with_media_note(content: list, note: str) -> list:
    """`content` with `note` as a text part ahead of the first text part (appended when there is
    none), so it is the first text of the turn whatever order the caller sent the parts in. The
    caller's own parts are left exactly as they were. See VIDEO_AUDIO_NOTE for why not system."""
    i = next((k for k, p in enumerate(content) if isinstance(p, dict) and p.get("type") == "text"),
             len(content))
    return content[:i] + [{"type": "text", "text": note}] + content[i:]


async def _with_video_soundtracks(content: list, tmp: list[Path], prep: "AudioPrep | None",
                                  enabled: bool) -> tuple[list, str | None, float]:
    """Normalised content plus each video's soundtrack, as an input_audio part after its video.

    Returns (content, state, seconds); state is None when the message carries no video, so a
    text/image/audio-only request is untouched and reports nothing. A message that already
    carries an audio part keeps exactly the parts the caller sent — the caller decided what the
    model should hear, and that is also what keeps a chunked segment (which is handed its own
    slice) from being given a second one.
    """
    videos = [i for i, p in enumerate(content)
              if isinstance(p, dict) and p.get("type") == "video_url"]
    if not videos:
        return content, None, 0.0
    if not enabled or _has_audio_part(content):
        return content, "off", 0.0
    out, states, total = [], [], 0.0
    for i, part in enumerate(content):
        out.append(part)
        if i not in videos:
            continue
        path = _file_uri_path((part.get("video_url") or {}).get("url"))
        if path is None or not path.is_file():
            states.append("none")
            continue
        wav, secs = await asyncio.to_thread(_video_soundtrack, path, tmp)
        if wav is None or secs < VIDEO_AUDIO_MIN_SECONDS:
            states.append("none")
            continue
        if secs > AUDIO_MAX_SECONDS:
            # Never a rejection: the frames are still a perfectly good answer to most questions,
            # and the note in the turn tells the model (and so the user) that the sound is missing.
            # With chunking on this cannot happen for video — every segment is <= 120 s.
            logger.info("video soundtrack of %s is %.0f s (> %.0f s ceiling): sending frames only",
                        path.name, secs, AUDIO_MAX_SECONDS)
            states.append("omitted_too_long")
            total = max(total, secs)
            continue
        out.append(await _engine_audio_part(None, wav, tmp, prep))
        _state["video_soundtracks_attached"] += 1
        states.append("attached")
        total += secs
    state = next((s for s in VIDEO_AUDIO_STATES if s in states), "none")
    # The model is told what the extra clip is IN THIS TURN, never in the system message.
    if state == "attached":
        out = _with_media_note(out, VIDEO_AUDIO_NOTE)
    elif state == "omitted_too_long":
        out = _with_media_note(out, VIDEO_AUDIO_OMITTED_NOTE)
    return out, state, round(total, 2)


def _media_report(prep: "AudioPrep | None") -> dict | None:
    """`media` for the response, or None when the request carried no video at all."""
    if prep is None or prep.video_audio is None:
        return None
    return {"video_audio": prep.video_audio, "video_audio_seconds": round(prep.video_audio_seconds, 2)}


def _with_media_report(payload: Any, prep: "AudioPrep | None") -> Any:
    """The engine's answer plus `media`, so a caller can see what the model was given. A request
    with no video is returned byte for byte — nothing changes for text, image or audio."""
    media = _media_report(prep)
    if media and isinstance(payload, dict):
        payload["media"] = media
    return payload


def _with_clamp_report(payload: Any, prep: "AudioPrep | None") -> Any:
    """The answer plus `usage.max_tokens_clamped` when the ceiling lowered max_tokens; else untouched."""
    clamp = prep.max_tokens_clamped if prep is not None else None
    if clamp and isinstance(payload, dict):
        usage = payload.get("usage")
        payload["usage"] = {**(usage if isinstance(usage, dict) else {}), "max_tokens_clamped": clamp}
    return payload


def _clamp_headers(prep: "AudioPrep | None") -> dict:
    """`X-Feiwa-Max-Tokens-Clamped: <requested, or the engine default>-><clamped>`, or nothing."""
    clamp = prep.max_tokens_clamped if prep is not None else None
    if not clamp:
        return {}
    asked = clamp["requested"] if clamp["requested"] is not None else ENGINE_DEFAULT_MAX_TOKENS
    return {CLAMP_HEADER: f"{asked}->{clamp['clamped']}"}


# ---------------------------------------------------------------- sampling floors


def _sampling_floors_value(raw: Any, where: str = SAMPLING_FLOORS_FIELD) -> "str | None":
    """A caller's `sampling_floors`, normalised: None when absent or empty, else "on" | "off"; anything else a 400."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return "on" if raw else "off"
    value = str(raw).strip().lower()
    if not value:
        return None
    if value not in SAMPLING_FLOORS_VALUES:
        raise HTTPException(400, f"{where} must be one of {list(SAMPLING_FLOORS_VALUES)}, got {raw!r}")
    return value


def _sampling_floors_on(body: Any) -> bool:
    """Whether the floors apply to this request: its own `sampling_floors` field, else the valve
    OMNI_SAMPLING_FLOORS."""
    value = _sampling_floors_value(body.get(SAMPLING_FLOORS_FIELD)) if isinstance(body, dict) else None
    return SAMPLING_FLOORS_ENABLED if value is None else value == "on"


def _with_header_sampling_floors(body: Any, headers) -> Any:
    """The body with an `X-Feiwa-Sampling-Floors` header folded in as `sampling_floors` (the body's own field wins);
    a bad header value is a 400 here, at the door."""
    value = _sampling_floors_value(headers.get(SAMPLING_FLOORS_HEADER), SAMPLING_FLOORS_HEADER)
    if value is None or not isinstance(body, dict):
        return body
    if _sampling_floors_value(body.get(SAMPLING_FLOORS_FIELD)) is not None:
        return body
    return {**body, SAMPLING_FLOORS_FIELD: value}


def _sampling_number(raw: Any) -> "float | None":
    """A caller's temperature as a finite number, or None (absent, a bool, non-numeric, NaN or infinite)."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _sampling_report(body: dict) -> dict:
    """What the engine is sent for this caller body (pure: no counters, the body untouched). Floors on: temperature
    absent, non-numeric or below SAMPLING_TEMPERATURE_FLOOR becomes the floor; an absent repetition_penalty becomes
    SAMPLING_REPETITION_PENALTY and, only then and only when the caller sent none, repetition_context_size becomes
    SAMPLING_REPETITION_CONTEXT. A caller's own penalty and context size are kept as sent. Floors off: the caller's
    values, None where it sent none. `_normalize_body` applies it per engine call; the chunked path reports it."""
    floors = _sampling_floors_on(body)
    temperature = body.get("temperature")
    penalty = body.get("repetition_penalty")
    context = body.get("repetition_context_size")
    floored = defaulted = False
    if floors:
        number = _sampling_number(temperature)
        if number is None or number < SAMPLING_TEMPERATURE_FLOOR:
            temperature, floored = SAMPLING_TEMPERATURE_FLOOR, True
        if penalty is None:
            penalty, defaulted = SAMPLING_REPETITION_PENALTY, True
            if context is None:
                context = SAMPLING_REPETITION_CONTEXT
    return {"floors": "on" if floors else "off", "temperature": temperature, "repetition_penalty": penalty,
            "repetition_context_size": context, "temperature_floored": floored, "penalty_defaulted": defaulted}


def _with_sampling_report(payload: Any, prep: "AudioPrep | None") -> Any:
    """`usage.feiwa_sampling`, what went to the engine, when the request was normalised; else untouched."""
    report = prep.sampling if prep is not None else None
    if report and isinstance(payload, dict):
        usage = payload.get("usage")
        payload["usage"] = {**(usage if isinstance(usage, dict) else {}), SAMPLING_FIELD: report}
    return payload


def _report_headers(prep: "AudioPrep | None") -> dict:
    """The response headers that say what the adapter did: the clamp,
    whether the loop guard ran for this request and whether the sampling floors applied."""
    headers = _clamp_headers(prep)
    enabled = prep.loop_guard_enabled if prep is not None else LOOP_GUARD_ENABLED
    headers[LOOP_GUARD_HEADER] = "on" if enabled else "off"
    sampling = prep.sampling if prep is not None else None
    floors = sampling["floors"] == "on" if sampling else SAMPLING_FLOORS_ENABLED
    headers[SAMPLING_FLOORS_HEADER] = "on" if floors else "off"
    return headers


async def _normalize_part(part: dict, tmp: list[Path], prep: "AudioPrep | None" = None) -> dict:
    t = part.get("type")
    if t == "input_audio":
        ia = part.get("input_audio") or {}
        fmt = (ia.get("format") or "wav").lower()
        data = ia.get("data", "")
        if isinstance(data, str) and data.startswith("data:"):
            fmt = _ext_from(data, "wav")
        if fmt == "wav":
            raw = data.partition(",")[2] if data.startswith("data:") else data
            try:
                decoded = base64.b64decode(raw)
            except (ValueError, TypeError, binascii.Error) as e:
                raise MediaError(f"input_audio data is not valid base64: {e}")
            return await _engine_audio_part(decoded, None, tmp, prep)
        src = await _fetch_to_file(data if data.startswith("data:") else f"data:audio/{fmt};base64,{data}", "audio", tmp)
        return await _engine_audio_part(None, src, tmp, prep)
    if t == "audio_url":
        ref = part.get("audio_url")
        url = ref.get("url") if isinstance(ref, dict) else ref
        if not url:
            raise MediaError("audio part has no url")
        # `_fetch_to_file` defaults an unrecognised extension to ".wav", so the suffix proves
        # nothing about the content: `_engine_audio_part` decides from the bytes.
        src = await _fetch_to_file(url, "audio", tmp)
        return await _engine_audio_part(None, src, tmp, prep)
    if t in VIDEO_PART_TYPES:
        ref = part.get("video_url") or part.get("video")
        url = ref.get("url") if isinstance(ref, dict) else ref
        if not url:
            raise MediaError("video part has no url")
        path = await _fetch_to_file(url, "video", tmp)
        return {"type": "video_url", "video_url": {"url": path.resolve().as_uri()}}
    return part


_template_efforts_cache: dict[str, "tuple[str, ...] | None"] = {}


def _template_efforts(model_dir: "str | None") -> "tuple[str, ...] | None":
    """The reasoning_effort values <model_dir>/chat_template.jinja accepts, or None when it enforces
    no set or cannot be read. Read once per model directory: the engine renders exactly this file
    (no config JSON of the three installed models carries a competing `chat_template`)."""
    if not model_dir:
        return None
    key = str(model_dir)
    if key not in _template_efforts_cache:
        try:
            text = (Path(key) / "chat_template.jinja").read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            text = ""
        m = REASONING_EFFORT_CLAUSE.search(text)
        found = tuple(re.findall(r"""['"]([^'"]*)['"]""", m.group(1))) if m else ()
        _template_efforts_cache[key] = found or None
    return _template_efforts_cache[key]


def _effort_unset(value: Any) -> bool:
    """What mlx-vlm reads as no effort at all (request_normalization.py:42-47)."""
    return value is None or (isinstance(value, str) and not value.strip())


def _map_reasoning_effort(body: dict, allowed: "tuple[str, ...] | None") -> None:
    """Fit the request's reasoning effort to what the chat template accepts (module docstring).

    `body` is _normalize_body's own copy, with `chat_template_kwargs` already a fresh dict and
    `enable_thinking` already mirrored into both places. With `allowed` None nothing is touched.
    """
    if not allowed:
        return
    ctk = body["chat_template_kwargs"]
    targets = [(body, "reasoning_effort"), (ctk, "reasoning_effort")]
    reasoning = body.get("reasoning")
    if isinstance(reasoning, str):
        targets.append((body, "reasoning"))
    elif isinstance(reasoning, dict) and "effort" in reasoning:
        body["reasoning"] = reasoning = dict(reasoning)
        targets.append((reasoning, "effort"))
    absent = all(_effort_unset(holder.get(key)) for holder, key in targets)
    for holder, key in targets:
        value = holder.get(key)
        if _effort_unset(value):
            continue
        effort = str(value).strip().lower()
        if effort in allowed:
            continue
        if effort in REASONING_EFFORT_OFF:
            del holder[key]
            body["enable_thinking"] = ctk["enable_thinking"] = False
            _state["reasoning_effort_mapped"] += 1
        elif REASONING_EFFORT_MAP.get(effort) in allowed:
            holder[key] = REASONING_EFFORT_MAP[effort]
            _state["reasoning_effort_mapped"] += 1
        else:
            del holder[key]
            _state["reasoning_effort_dropped"] += 1
            logger.warning("reasoning effort %r dropped: the chat template accepts only %s", value, allowed)
    if isinstance(body.get("reasoning"), dict) and not body["reasoning"]:
        del body["reasoning"]
    if absent and body["enable_thinking"] and REASONING_EFFORT_DEFAULT in allowed:
        body["reasoning_effort"] = REASONING_EFFORT_DEFAULT


def _force_reasoning_effort(body: dict, allowed: "tuple[str, ...] | None") -> None:
    """

    Only for a template that enforces a set holding the forced value (Qwen3.8: xhigh), so omni's
    Nemotron and Qwen3.6 bodies are never touched. Every turn the knob reaches is counted.
    """
    if not REASONING_EFFORT_FORCED or not allowed or REASONING_EFFORT_FORCED not in allowed:
        return
    ctk = body["chat_template_kwargs"]
    body["enable_thinking"] = ctk["enable_thinking"] = True
    body["reasoning_effort"] = ctk["reasoning_effort"] = REASONING_EFFORT_FORCED
    for key in THINKING_OVERRIDE_FIELDS:
        body.pop(key, None)
        ctk.pop(key, None)
    _state["reasoning_effort_forced"] += 1


def _reasoning_effort_report(model_dir: "str | None") -> dict:
    allowed = _template_efforts(model_dir)
    forced = REASONING_EFFORT_FORCED if allowed and REASONING_EFFORT_FORCED in allowed else None
    return {"enforced": list(allowed) if allowed else None,
            "default": REASONING_EFFORT_DEFAULT if allowed and REASONING_EFFORT_DEFAULT in allowed else None,
            "forced": forced, "forced_turns": _state["reasoning_effort_forced"],
            "mapped": _state["reasoning_effort_mapped"], "dropped": _state["reasoning_effort_dropped"]}


# ---------------------------------------------------------------- client images decode before the engine sees them
ENGINE_IMAGE_PART_TYPES = ("image_url", "input_image")


def _image_part_url(part: dict) -> Any:
    ref = part.get("image_url")
    return ref.get("url") if isinstance(ref, dict) else ref


def _check_image_data_uri(url: str, label: str) -> None:
    """Raise MediaError unless `url` (a data: URI) opens the way mlx-vlm's `load_image` will open it."""
    head, sep, payload = url.partition(",")
    if not sep:
        raise MediaError(f"{label}: the data URI has no ',' before its payload")
    if not head.startswith("data:image/"):
        # load_image decodes only `data:image/...`; anything else it would try to open as a file path.
        raise MediaError(f"{label}: an image data URI must start with 'data:image/' (got {head[:40]!r})")
    try:
        raw = base64.b64decode(payload)
    except (ValueError, TypeError, binascii.Error) as e:
        raise MediaError(f"{label} could not be decoded (bad base64): {e}")
    try:
        with Image.open(BytesIO(raw)) as im:
            ImageOps.exif_transpose(im).load()
    except Exception as e:   # PIL raises SyntaxError, OSError, UnidentifiedImageError, DecompressionBombError ...
        raise MediaError(f"{label} could not be decoded as an image ({type(e).__name__}: {e})")


async def _check_client_images(messages: list) -> None:
    """Every data: image the engine would load from this request's user turns decodes, or MediaError (400)."""
    n = 0
    for mi, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        for pi, part in enumerate(m["content"]):
            if not isinstance(part, dict) or part.get("type") not in ENGINE_IMAGE_PART_TYPES:
                continue
            n += 1
            url = _image_part_url(part)
            if isinstance(url, str) and url.startswith("data:"):
                await asyncio.to_thread(_check_image_data_uri, url, f"image attachment {n} (message {mi}, part {pi})")


async def _normalize_body(body: dict, tmp: list[Path], prep: "AudioPrep | None" = None) -> dict:
    body = dict(body)
    body.pop("chunking", None)   # Box 3 extension; the engine never sees it
    video_audio = _video_audio_enabled(body)
    body.pop("video_audio", None)   # likewise
    loop_guard = _loop_guard_on(body)
    body.pop(LOOP_GUARD_FIELD, None)   # likewise; the guard works on the answer, not the request
    sampling = _sampling_report(body)   # read off the caller's body, applied at the end
    body.pop(SAMPLING_FLOORS_FIELD, None)   # likewise; the floors are applied to the sampling fields below
    if prep is not None:
        prep.loop_guard_enabled = loop_guard
    if body.get("model") != SERVED_NAME:
        raise HTTPException(404, f"unknown model {body.get('model')!r}; this endpoint serves {SERVED_NAME!r}")
    body["model"] = await _engine_model()
    ctk = dict(body.get("chat_template_kwargs") or {})
    ctk.setdefault("enable_thinking", body["enable_thinking"] if isinstance(body.get("enable_thinking"), bool) else DEFAULT_THINKING)
    body["chat_template_kwargs"] = ctk
    body["enable_thinking"] = bool(ctk["enable_thinking"])
    _map_reasoning_effort(body, _template_efforts(body["model"]))
    _force_reasoning_effort(body, _template_efforts(body["model"]))
    # Before any media is fetched or converted: an undecodable client image is a 400, not an engine 500.
    await _check_client_images(body.get("messages", []))
    msgs, video_states, video_seconds = [], [], 0.0
    for m in body.get("messages", []):
        if isinstance(m.get("content"), list):
            m = dict(m)
            m["content"] = [await _normalize_part(p, tmp, prep) if isinstance(p, dict) else p for p in m["content"]]
            # Every video that reached here is a local file now, so its soundtrack can be read
            # off disk; a message that already carries audio keeps exactly what the caller sent.
            # Only user messages: mlx_vlm.server collects media from those alone (server/
            # openai.py `if message.role == "user"`), so a clip anywhere else reaches no model.
            if m.get("role") == "user":
                m["content"], state, secs = await _with_video_soundtracks(m["content"], tmp, prep, video_audio)
                if state is not None:
                    video_states.append(state)
                    video_seconds += secs
        msgs.append(m)
    video_state = next((s for s in VIDEO_AUDIO_STATES if s in video_states), None)
    # The note about the soundtrack is already in the user turn that carries the video
    # (`_with_video_soundtracks`); the caller's system message is passed on untouched.
    if prep is not None and video_state is not None:
        prep.video_audio, prep.video_audio_seconds = video_state, video_seconds
    body["messages"] = msgs
    n_text = _count_text_tokens(msgs)   # -1: no tokenizer to count with, so neither refuse nor clamp
    if n_text > MAX_CONTEXT - MIN_ANSWER_TOKENS:
        raise HTTPException(400, {
            "error": "prompt too long",
            "prompt_text_tokens": n_text, "max_tokens": int(body.get("max_tokens") or 0),
            "context_ceiling": MAX_CONTEXT, "min_answer_tokens": MIN_ANSWER_TOKENS,
            "hint": f"this endpoint enforces a {MAX_CONTEXT:,}-token context ceiling and keeps "
                    f"{MIN_ANSWER_TOKENS:,} of it for the answer; shorten the prompt",
        })
    budget = MAX_CONTEXT - n_text
    requested = body.get("max_tokens")
    asked = ENGINE_DEFAULT_MAX_TOKENS if requested is None else int(requested)
    if n_text >= 0 and asked > budget:
        body["max_tokens"] = budget
        _state["max_tokens_clamped"] += 1
        clamp = {"requested": None if requested is None else asked, "clamped": budget,
                 "prompt_text_tokens": n_text, "context_ceiling": MAX_CONTEXT}
        if prep is not None:
            prep.max_tokens_clamped = clamp
        logger.info("max_tokens %s -> %d: the prompt's %d text tokens leave %d of the %d-token ceiling",
                    asked if requested is not None else f"unset (engine default {asked})", budget, n_text,
                    budget, MAX_CONTEXT)
    # The sampling floors, last, so the prompt and the token budget above are exactly what they were: the
    # floors touch temperature / repetition_penalty / repetition_context_size and nothing else. Off (the valve, or the
    # request said so): the caller's sampling goes out as sent. Counted per engine call.
    if sampling["floors"] == "on":
        body["temperature"] = sampling["temperature"]
        body["repetition_penalty"] = sampling["repetition_penalty"]
        if sampling["repetition_context_size"] is not None:
            body["repetition_context_size"] = sampling["repetition_context_size"]
        _state["sampling_floors_temperature"] += int(sampling["temperature_floored"])
        _state["sampling_floors_penalty"] += int(sampling["penalty_defaulted"])
    elif SAMPLING_FLOORS_ENABLED:
        _state["sampling_floors_overridden"] += 1   # the valve is on and this request said off
    if prep is not None:
        prep.sampling = sampling
    return body


def _cleanup(tmp: list[Path]):
    for p in tmp:
        try:
            p.unlink()
        except OSError:
            pass


def _rename_model(obj: Any) -> Any:
    if isinstance(obj, dict) and "model" in obj:
        obj["model"] = SERVED_NAME
    return obj


def _note_peak_memory(payload: Any) -> None:
    """The engine reports mx.get_peak_memory() per request (timings.peak_memory, GB).
    Exposed on /health because on this box peak *prefill* memory, not the KV cache, is
    what can take the machine down (the design review)."""
    if not isinstance(payload, dict):
        return
    peak = (payload.get("timings") or {}).get("peak_memory")
    if isinstance(peak, (int, float)) and peak > 0:
        _state["engine_peak_memory_gb"] = round(float(peak), 2)
        _state["engine_peak_memory_gb_max"] = round(max(float(peak), _state["engine_peak_memory_gb_max"] or 0.0), 2)


# ---------------------------------------------------------------- the <unk>-flood guard


def _is_unk_flood(content) -> bool:
    """True when `content` is an unknown-token flood rather than an answer.

    Whitespace is removed first, so "<unk> <unk> ..." counts the same as "<unk><unk>...".
    A sentence that merely quotes the token once is far under the ratio, and the minimum
    repeat count makes that explicit.
    """
    if not isinstance(content, str):
        return False
    compact = re.sub(r"\s+", "", content)
    if not compact:
        return False
    hits = compact.count(UNK_TOKEN)
    return hits >= UNK_FLOOD_MIN_REPEATS and hits * len(UNK_TOKEN) >= UNK_FLOOD_RATIO * len(compact)


def _answer_text(payload) -> str:
    """The assistant content of a non-streamed completion, or ""."""
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    return ((choices[0].get("message") or {}).get("content") or "")


def _delta_text(chunk) -> str:
    """The assistant content of one streamed chunk, or ""."""
    if not isinstance(chunk, dict):
        return ""
    choices = chunk.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    return ((choices[0].get("delta") or {}).get("content") or "")


def _unk_flood_detail(sample_counts: list[int], retried: bool) -> dict:
    """The 502 body. It names the clip's sample count, because a new failing length is only
    findable from the numbers that produced it."""
    clip = ", ".join(str(n) for n in sample_counts) if sample_counts else "no audio in this request"
    return {
        "error": "audio encoder produced no usable output",
        "message": ("the audio encoder produced no usable output for this clip — the model "
                    f"returned only {UNK_TOKEN} tokens. Audio sent (16 kHz samples): {clip}."
                    + (" A retry at a different clip length did the same."
                       if retried else " The request carried no audio to re-cut.")),
        "audio_samples_16k": sample_counts,
        "hint": ("mlx-vlm 0.6.17 poisons the speech encoder at certain clip lengths "
                 "(the design review). Re-record or re-cut the clip — a length "
                 "10 ms either side works — and report the sample count above to Box 3."),
    }


async def _post_engine(engine_body: dict) -> tuple[int, Any]:
    """One POST to the engine -> (status, parsed body). An engine 4xx/5xx is returned, not
    raised (each caller reports it its own way); a transport failure is a 502."""
    try:
        r = await _client.post(f"{ENGINE_URL}/v1/chat/completions", json=engine_body)
    except httpx.HTTPError as e:
        _state["errors"] += 1
        raise HTTPException(502, f"engine error: {e}")
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, {"error": r.text[:500]}


async def _retry_with_padded_audio(body: dict, tmp: list[Path]) -> tuple[int, Any, list[int]]:
    """Re-run one non-streaming request with every audio clip AUDIO_PAD_SAMPLES longer.

    A different length dodges any failing length not yet mapped; `_safe_audio_length` keeps the
    retry out of the masked class as well. The caller already holds an admission permit, so
    this does not take a second one. Media is re-materialised into the same `tmp` list.
    """
    prep = AudioPrep(extra_pad=AUDIO_PAD_SAMPLES)
    engine_body = await _normalize_body({**body, "stream": False}, tmp, prep)
    status, payload = await _post_engine(engine_body)
    return status, payload, prep.sample_counts


async def _guard_unk_flood(payload: Any, body: dict, tmp: list[Path],
                           sample_counts: list[int]) -> Any:
    """The payload to return, or HTTPException(502) — never a flood."""
    text = _answer_text(payload)
    if not _is_unk_flood(text):
        return payload
    _state["unk_floods"] += 1
    logger.warning("<unk> flood: %d of %d non-space characters of the answer are %r; "
                   "audio sent (16 kHz samples): %s. Retrying once with +%d samples.",
                   text.count(UNK_TOKEN) * len(UNK_TOKEN), len(re.sub(r"\s+", "", text)),
                   UNK_TOKEN, sample_counts or "none", AUDIO_PAD_SAMPLES)
    if sample_counts:
        status, retried, counts = await _retry_with_padded_audio(body, tmp)
        if status < 400 and not _is_unk_flood(_answer_text(retried)):
            _state["unk_flood_retries_ok"] += 1
            logger.warning("<unk> flood cleared on the padded retry (clips now %s samples)", counts)
            return retried
    _state["errors"] += 1
    raise HTTPException(502, _unk_flood_detail(sample_counts, retried=bool(sample_counts)))


async def _sse_from_payload(payload: dict):
    """A finished non-streamed completion replayed as an OpenAI stream."""
    choice = (payload.get("choices") or [{}])[0]
    head = {"id": payload.get("id") or f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion.chunk",
            "created": payload.get("created") or int(time.time()), "model": SERVED_NAME}
    content = ((choice.get("message") or {}).get("content") or "")
    yield "data: " + json.dumps({**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                                                      "finish_reason": None}]}) + "\n\n"
    tail = {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}]}
    if payload.get("usage"):
        tail["usage"] = payload["usage"]
    yield "data: " + json.dumps(tail) + "\n\n"
    yield "data: [DONE]\n\n"


async def _stream_unk_recovery(body: dict, tmp: list[Path], sample_counts: list[int]):
    """A streamed answer whose first tokens are an <unk> flood.

    Nothing has reached the client yet — the probe prefix was held back — so the request is
    redone once with every clip padded and the answer replayed as one delta. If that floods
    too the stream carries an in-band error: the 200 and its headers left long ago, so there
    is no 502 left to send, but the markup is still not delivered as an answer.
    """
    _state["unk_floods"] += 1
    logger.warning("<unk> flood on a streamed request; audio sent (16 kHz samples): %s. "
                   "Retrying once with +%d samples.", sample_counts or "none", AUDIO_PAD_SAMPLES)
    good = None
    if sample_counts:
        try:
            status, retried, counts = await _retry_with_padded_audio(body, tmp)
        except HTTPException as e:
            logger.warning("the padded retry failed: HTTP %s: %s", e.status_code, e.detail)
        else:
            if status < 400 and not _is_unk_flood(_answer_text(retried)):
                _state["unk_flood_retries_ok"] += 1
                logger.warning("<unk> flood cleared on the padded retry (clips now %s samples)", counts)
                good = retried
    if good is not None:
        _state["served"] += 1
        _note_peak_memory(good)
        async for frame in _sse_from_payload(good):
            yield frame
        return
    _state["errors"] += 1
    detail = _unk_flood_detail(sample_counts, retried=bool(sample_counts))
    yield "data: " + json.dumps({"error": {"message": detail["message"], "type": "unk_flood",
                                           "code": 502, "audio_samples_16k": sample_counts,
                                           "hint": detail["hint"]}}) + "\n\n"
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------- the loop guard

_LOOP_LAST_ALNUM = re.compile(r"[^\W_]")   # a letter or digit (\w without the underscore)
_LOOP_SENTENCE_END = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*(?=\s|$)|\n")


def _loop_guard_value(raw: Any) -> "str | None":
    """A caller's `loop_guard`, normalised: None when absent or empty, else "on" | "off"; anything else a 400."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return "on" if raw else "off"
    value = str(raw).strip().lower()
    if not value:
        return None
    if value not in LOOP_GUARD_VALUES:
        raise HTTPException(400, f"{LOOP_GUARD_FIELD} must be one of {list(LOOP_GUARD_VALUES)}, got {raw!r}")
    return value


def _loop_guard_on(body: Any) -> bool:
    """Whether the guard runs for this request: its own `loop_guard` field, else the valve OMNI_LOOP_GUARD."""
    value = _loop_guard_value(body.get(LOOP_GUARD_FIELD)) if isinstance(body, dict) else None
    return LOOP_GUARD_ENABLED if value is None else value == "on"


def _loop_period(text: Any, blocks: int = 2) -> "int | None":
    """The smallest period p (LOOP_GUARD_MIN_PERIOD_CHARS <= p <= min(len/blocks, LOOP_GUARD_MAX_PERIOD_CHARS)) whose
    last `blocks` blocks of p characters are equal (2: text[-p:] == text[-2p:-p]; the stream asks for 3), trailing
    whitespace ignored, or None. A `length` finish cuts the loop anywhere, and a periodic tail stays periodic
    wherever it is cut. The cycle must contain a letter or digit (a rule line of 50 "=" is not a sentence loop): the
    LAST one, at j, is found once and p starts at n - j, so a long run of punctuation or emoji costs one scan, not
    one per period. A one-character and a 16-character test reject almost every p before the full compare; the
    period cap bounds the rest."""
    if not isinstance(text, str):
        return None
    t = text.rstrip()
    n = len(t)
    if n < LOOP_GUARD_MIN_CHARS:
        return None
    m = _LOOP_LAST_ALNUM.search(t[::-1])   # one C-speed scan for the last letter or digit
    if m is None:
        return None
    j = n - 1 - m.start()
    last = t[-1]
    k = min(16, LOOP_GUARD_MIN_PERIOD_CHARS)
    tail = t[-k:]
    for p in range(max(1, LOOP_GUARD_MIN_PERIOD_CHARS, n - j), min(n // blocks, LOOP_GUARD_MAX_PERIOD_CHARS) + 1):
        if t[n - 1 - p] != last or t[n - p - k:n - p] != tail:
            continue
        block = t[n - p:]
        if all(t[n - (b + 1) * p:n - b * p] == block for b in range(1, blocks)):
            return p
    return None


def _loop_sentence_spans(text: str) -> list:
    """[(start, end, normalised sentence)] for every sentence of >= LOOP_GUARD_SENTENCE_MIN_CHARS: split at
    sentence ends and newlines, stripped, lower-cased, runs of whitespace collapsed."""
    out, pos = [], 0
    ends = [m.end() for m in _LOOP_SENTENCE_END.finditer(text)]
    for end in ends + ([len(text)] if not ends or ends[-1] < len(text) else []):
        norm = re.sub(r"\s+", " ", text[pos:end].strip().lower())
        if len(norm) >= LOOP_GUARD_SENTENCE_MIN_CHARS:
            out.append((pos, end, norm))
        pos = end
    return out


def _loop_sentence_stats(text: Any) -> "tuple[int, int]":
    """(sentences, distinct sentences) of `text`, as detector (b) counts them."""
    if not isinstance(text, str):
        return 0, 0
    norms = [s for _a, _b, s in _loop_sentence_spans(text)]
    return len(norms), len(set(norms))


def _is_loop(text: Any) -> bool:
    """True when `text` is a repetition loop: (a) an exactly periodic tail (`_loop_period`), or (b) at least
    LOOP_GUARD_MIN_SENTENCES sentences of which at most LOOP_GUARD_MAX_DISTINCT_RATIO are distinct. (a) catches a
    cycle at any granularity, mid-sentence cuts included; (b) catches a loop that drifts (a sentence varied now
    and then breaks exact periodicity but not the repetition)."""
    if not isinstance(text, str) or not text.strip():
        return False
    if _loop_period(text) is not None:
        return True
    total, distinct = _loop_sentence_stats(text)
    return total >= LOOP_GUARD_MIN_SENTENCES and distinct / total <= LOOP_GUARD_MAX_DISTINCT_RATIO


def _truncate_loop(text: str) -> str:
    """`text` with the loop cut off. A periodic tail is walked back to where the periodicity starts (s, the
    smallest index with text[i] == text[i + p] for every i >= s) and ONE cycle is kept - text[:s + p] - then
    trimmed to its last sentence end; otherwise the text is cut before the first sentence that repeats an earlier
    one. Never less than LOOP_GUARD_MIN_KEEP_CHARS: the original text is returned instead."""
    if not isinstance(text, str):
        return text
    t = text.rstrip()
    p = _loop_period(t)
    if p is not None:
        s = len(t) - 2 * p
        while s > 0 and t[s - 1] == t[s - 1 + p]:
            s -= 1
        keep = t[:s + p]
        ends = [m.end() for m in _LOOP_SENTENCE_END.finditer(keep)]
        if ends:
            keep = keep[:ends[-1]]
    else:
        seen, cut = set(), None
        for start, _end, norm in _loop_sentence_spans(t):
            if norm in seen:
                cut = start
                break
            seen.add(norm)
        keep = t if cut is None else t[:cut]
    keep = keep.rstrip()
    return keep if len(keep) >= LOOP_GUARD_MIN_KEEP_CHARS else text


def _with_loop_guard_report(payload: Any, prep: "AudioPrep | None") -> Any:
    """`usage.loop_guard` when the guard acted on this request; else untouched."""
    report = prep.loop_guard if prep is not None else None
    if report and isinstance(payload, dict):
        usage = payload.get("usage")
        payload["usage"] = {**(usage if isinstance(usage, dict) else {}), LOOP_GUARD_FIELD: report}
    return payload


async def _guard_loop(payload: Any, body: dict, tmp: list[Path], prep: "AudioPrep | None") -> Any:
    """The payload to return - never a loop, never an error because of one. `body` is the ORIGINAL caller body;
    the caller already holds the admission permit (the re-ask is a second engine call inside it, like the
    <unk> retry). One re-ask with temperature >= LOOP_GUARD_RETRY_TEMPERATURE and, unless the caller set its own
    repetition_penalty, LOOP_GUARD_REPETITION_PENALTY over LOOP_GUARD_REPETITION_CONTEXT tokens; the caller's
    seed, top_p and max_tokens are kept. A clean re-ask is returned; else the first answer, cut to
    one cycle, with finish_reason "stop" and the engine's own token counts."""
    if not isinstance(payload, dict) or not _loop_guard_on(body):
        return payload
    choice = (payload.get("choices") or [{}])[0]
    if not isinstance(choice, dict) or choice.get("finish_reason") != "length":
        return payload
    text = _answer_text(payload)
    if not _is_loop(text):
        return payload
    period = _loop_period(text)
    total, distinct = _loop_sentence_stats(text)
    _state["loop_guard_detections"] += 1
    logger.warning("loop guard: answer is a repetition loop (%d chars, period %s, %d sentences / %d distinct, "
                   "finish_reason %s; temperature %s, max_tokens %s). Re-asking once.",
                   len(text), period, total, distinct, choice.get("finish_reason"), body.get("temperature"),
                   body.get("max_tokens"))
    try:
        caller_t = float(body.get("temperature") or 0.0)
    except (TypeError, ValueError):
        caller_t = 0.0
    # `body` is the caller's, so the penalty test below reads what the CALLER sent, not the floors' default. The re-ask
    # goes through `_normalize_body` like any engine call, so the sampling floors see it too; its temperature
    # (>= 0.6) and penalty already sit above them, so they change nothing here.
    retry_body = {**body, "stream": False, "temperature": max(caller_t, LOOP_GUARD_RETRY_TEMPERATURE)}
    if body.get("repetition_penalty") is None:
        retry_body["repetition_penalty"] = LOOP_GUARD_REPETITION_PENALTY
        retry_body["repetition_context_size"] = LOOP_GUARD_REPETITION_CONTEXT
    retry = {"temperature": retry_body["temperature"], "repetition_penalty": retry_body.get("repetition_penalty"),
             "repetition_context_size": retry_body.get("repetition_context_size")}
    report = {"detected": True, "period_chars": period, "retry": retry}
    outcome = "loop"
    try:
        engine_body = await _normalize_body(retry_body, tmp, AudioPrep())
        status, retried = await _post_engine(engine_body)
    except (HTTPException, MediaError) as e:
        status, retried = getattr(e, "status_code", 502), None
        outcome = f"error: HTTP {status}"
    if retried is not None:
        rtext = _answer_text(retried)
        rchoice = ((retried.get("choices") or [{}])[0] or {}) if isinstance(retried, dict) else {}
        rfinish = rchoice.get("finish_reason") if isinstance(rchoice, dict) else None
        if status >= 400:
            outcome = f"error: HTTP {status}"
        elif not rtext.strip() or _is_unk_flood(rtext):
            outcome = "empty"
        elif rfinish != "length" or not _is_loop(rtext):   # judged like the first answer
            _state["loop_guard_retries_ok"] += 1
            logger.warning("loop guard: the re-ask is clean (%d chars, finish_reason %s)", len(rtext), rfinish)
            first_usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
            first = {"completion_tokens": first_usage.get("completion_tokens"), "finish_reason": "length"}
            if prep is not None:
                prep.loop_guard = {**report, "action": "retried", "first_attempt": first}
                return _with_loop_guard_report(retried, prep)
            usage = retried.get("usage")
            retried["usage"] = {**(usage if isinstance(usage, dict) else {}),
                                LOOP_GUARD_FIELD: {**report, "action": "retried", "first_attempt": first}}
            return retried
    cut = _truncate_loop(text)
    _state["loop_guard_truncated"] += 1
    logger.warning("loop guard: re-ask did not help (%s); returning the first answer cut from %d to %d chars",
                   outcome, len(text), len(cut))
    choice["message"]["content"] = cut
    choice["finish_reason"] = "stop"
    report = {**report, "action": "truncated", "retry_result": outcome, "chars_before": len(text),
              "chars_after": len(cut)}
    if prep is not None:
        prep.loop_guard = report
        return _with_loop_guard_report(payload, prep)
    usage = payload.get("usage")
    payload["usage"] = {**(usage if isinstance(usage, dict) else {}), LOOP_GUARD_FIELD: report}
    return payload


# ---------------------------------------------------------------- long media: chunking
#
# The encoder ceiling (399 s audio) and the 64-frame video sampler make one engine call the
# wrong unit for a long recording. Split it, run every segment through the ordinary
# single-request path (same normalisation, admission control and context ceiling), stitch.


def _chunk_mode(body: dict) -> str:
    mode = str(body.get("chunking") or "auto").lower()
    if mode not in CHUNK_MODES:
        raise HTTPException(400, f"chunking must be one of {list(CHUNK_MODES)}, got {body.get('chunking')!r}")
    return mode


def _ts(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def _wav_file_seconds(path: Path) -> float:
    import wave
    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / float(w.getframerate() or 16000)
    except (wave.Error, EOFError, OSError, ValueError):
        return -1.0


def _video_seconds(path: Path) -> float:
    """Duration from the container via OpenCV (the engine's own decoder); -1.0 if unknown.

    Blocking (cv2 opens and demuxes the file): coroutines call it via asyncio.to_thread.
    """
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
    finally:
        cap.release()
    return frames / fps if frames > 0 and fps > 0 else -1.0


async def _materialize_audio(part: dict, tmp: list[Path]) -> tuple[dict, Path | None, float]:
    """(part to send, local 16 kHz mono WAV or None, seconds).

    A short PCM WAV `input_audio` is returned untouched (no conversion, no change in behaviour).
    Anything else is fetched and converted once, and the part is rewritten to point at the local
    WAV so the normal path does not fetch it again.
    """
    if part.get("type") == "input_audio":
        ia = part.get("input_audio") or {}
        fmt = (ia.get("format") or "wav").lower()
        data = ia.get("data", "")
        if isinstance(data, str) and data.startswith("data:"):
            fmt = _ext_from(data, "wav")
        if fmt == "wav":
            raw = data.partition(",")[2] if data.startswith("data:") else data
            try:
                decoded = base64.b64decode(raw)
            except (ValueError, TypeError, binascii.Error) as e:
                raise MediaError(f"input_audio data is not valid base64: {e}")
            secs = _wav_duration_seconds(decoded)
            if 0 <= secs <= AUDIO_MAX_SECONDS:
                return part, None, secs
            src = MEDIA_TMP / f"{uuid.uuid4().hex}.wav"
            tmp.append(src)
            await asyncio.to_thread(src.write_bytes, decoded)
        else:
            src = await _fetch_to_file(data if data.startswith("data:") else f"data:audio/{fmt};base64,{data}", "audio", tmp)
    else:
        ref = part.get("audio_url")
        url = ref.get("url") if isinstance(ref, dict) else ref
        if not url:
            raise MediaError("audio part has no url")
        src = await _fetch_to_file(url, "audio", tmp)
    wav = await asyncio.to_thread(_to_wav16k, src, tmp)
    secs = await asyncio.to_thread(_wav_file_seconds, wav)
    if secs < 0:
        raise MediaError("could not determine the duration of this audio; re-encode it as 16 kHz mono PCM WAV")
    return {"type": "audio_url", "audio_url": {"url": wav.resolve().as_uri()}}, wav, secs


async def _plan_chunks(body: dict, tmp: list[Path]) -> tuple[dict, list]:
    """Find media parts too long for one engine call.

    Returns (body, [(message_index, part_index, kind, local_path, seconds)]). With chunking off
    (per request, or OMNI_CHUNKING=0 for this instance) the body is returned untouched, so the
    old behaviour is exactly preserved.
    """
    if not CHUNKING_ENABLED or body.get("model") != SERVED_NAME or _chunk_mode(body) == "off":
        return body, []
    body = dict(body)
    messages, found = [], []
    for mi, m in enumerate(body.get("messages") or []):
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            m = dict(m)
            content = list(m["content"])
            for pi, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                t = part.get("type")
                if t in ("input_audio", "audio_url"):
                    content[pi], wav, secs = await _materialize_audio(part, tmp)
                    if wav is not None and secs > AUDIO_MAX_SECONDS:
                        found.append((mi, pi, "audio", wav, secs))
                elif t in VIDEO_PART_TYPES:
                    ref = part.get("video_url") or part.get("video")
                    url = ref.get("url") if isinstance(ref, dict) else ref
                    if not url:
                        raise MediaError("video part has no url")
                    path = await _fetch_to_file(url, "video", tmp)
                    content[pi] = {"type": "video_url", "video_url": {"url": path.resolve().as_uri()}}
                    secs = await asyncio.to_thread(_video_seconds, path)
                    if secs > VIDEO_MAX_SECONDS:
                        found.append((mi, pi, "video", path, secs))
            m["content"] = content
        messages.append(m)
    body["messages"] = messages
    return body, found


def _split_wav(path: Path, tmp: list[Path]) -> list[tuple[float, float, Path]]:
    """Cut a 16 kHz mono PCM WAV into pieces of at most AUDIO_CHUNK_SECONDS, each cut placed at
    the quietest 50 ms window in the AUDIO_SPLIT_SEARCH_SECONDS before the limit - between
    words, not through one. No piece is shorter than VIDEO_MIN_SEGMENT_SECONDS.

    Blocking (reads and writes the whole recording): callers are coroutines and use to_thread.
    """
    import wave
    import numpy as np
    with wave.open(str(path)) as w:
        rate, width, channels, n = w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    if width != 2 or channels != 1:
        raise MediaError("internal: chunking expects 16-bit mono PCM")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    target, search, win = int(AUDIO_CHUNK_SECONDS * rate), int(AUDIO_SPLIT_SEARCH_SECONDS * rate), max(int(0.05 * rate), 1)
    min_tail = int(VIDEO_MIN_SEGMENT_SECONDS * rate)
    cuts = [0]
    while n - cuts[-1] > target:
        # Never place a cut that would leave a scrap shorter than VIDEO_MIN_SEGMENT_SECONDS at
        # the end: the quiet point can legitimately fall at the very limit, and a 5 s tail then
        # costs a whole engine call. Pulling the search window forward keeps every cut on a
        # quiet point and every piece inside the chunk limit, which merging the tail would not.
        hi = min(cuts[-1] + target, n - min_tail)
        lo = max(hi - search, cuts[-1] + win)
        if hi <= lo:   # min_tail wider than the search window: fall back to the plain limit
            hi = cuts[-1] + target
            lo = max(hi - search, cuts[-1] + win)
        seg = x[lo:hi]
        k = len(seg) // win
        cut = hi if k == 0 else lo + int(np.argmin((seg[: k * win].reshape(k, win) ** 2).mean(axis=1))) * win + win // 2
        cuts.append(cut)
    cuts.append(n)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        piece = MEDIA_TMP / f"{uuid.uuid4().hex}.wav"
        with wave.open(str(piece), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes(raw[a * 2:b * 2])
        tmp.append(piece)
        out.append((a / rate, b / rate, piece))
    return out


def _cut_video_opencv(path: Path, start: float, end: float, dst: Path) -> bool:
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or w <= 0 or h <= 0:
            return False
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        written = 0
        for _ in range(int((end - start) * fps)):
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame); written += 1
        writer.release()
        return written > 0
    finally:
        cap.release()


def _split_video(path: Path, seconds: float, tmp: list[Path]) -> list[tuple[float, float, Path]]:
    """Fixed VIDEO_CHUNK_SECONDS segments. `avconvert -p PresetPassthrough` trims without
    re-encoding (fast; cuts land on the nearest keyframe); OpenCV re-encodes a segment when
    avconvert cannot handle the container. A tail shorter than VIDEO_MIN_SEGMENT_SECONDS is
    absorbed into the segment before it, so a 121 s clip is one segment, not 120 s + 1 s.

    Blocking (avconvert / OpenCV): callers are coroutines and use asyncio.to_thread.
    """
    out, start = [], 0.0
    while start < seconds - 0.5:
        end = min(start + VIDEO_CHUNK_SECONDS, seconds)
        if seconds - end < VIDEO_MIN_SEGMENT_SECONDS:
            end = seconds   # absorb the degenerate tail rather than emit a segment for it
        dst = MEDIA_TMP / f"{uuid.uuid4().hex}.mov"
        ok = False
        try:
            subprocess.run(["avconvert", "--source", str(path), "--output", str(dst), "--preset", "PresetPassthrough",
                            "--start", f"{start:.3f}", "--duration", f"{end - start:.3f}", "--replace"],
                           check=True, capture_output=True, timeout=600)
            ok = dst.exists() and _video_seconds(dst) > 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        if not ok:
            dst.unlink(missing_ok=True)
            dst = dst.with_suffix(".mp4")
            if not _cut_video_opencv(path, start, end, dst):
                raise MediaError(f"could not cut the video segment {_ts(start)}–{_ts(end)}")
        tmp.append(dst)
        out.append((start, end, dst))
        start = end
    return out


async def _engine_complete(body: dict) -> dict:
    """One non-streaming request through the ordinary path; raises HTTPException on failure."""
    tmp: list[Path] = []
    try:
        prep = AudioPrep()
        engine_body = await _normalize_body({**body, "stream": False}, tmp, prep)
        await _acquire()
        try:
            status, payload = await _post_engine(engine_body)
            if status < 400:
                # Inside the permit: the <unk>-flood retry is a second engine call and must
                # not slip past admission control.
                payload = await _guard_unk_flood(payload, {**body, "stream": False}, tmp,
                                                 prep.sample_counts)
                payload = await _guard_loop(payload, {**body, "stream": False}, tmp, prep)
        finally:
            _release()
        if status >= 400:
            _state["errors"] += 1
            raise HTTPException(status, payload)
        _state["served"] += 1
        _note_peak_memory(payload)
        return _rename_model(payload)
    finally:
        _cleanup(tmp)


def _with_note(messages: list, note: str) -> list:
    """Prepend a system note, merging into an existing leading system message (several chat
    templates reject a second system message or one that is not first)."""
    messages = [dict(m) if isinstance(m, dict) else m for m in messages]
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        c = messages[0].get("content")
        if isinstance(c, list):
            messages[0]["content"] = list(c) + [{"type": "text", "text": note}]
        else:
            messages[0]["content"] = f"{c}\n\n{note}" if c else note
        return messages
    return [{"role": "system", "content": note}] + messages


def _error_text(e: BaseException) -> str:
    """One short line naming what went wrong, for a per-segment `error` field."""
    detail = getattr(e, "detail", None)
    if detail is None:
        detail = str(e) or type(e).__name__
    if not isinstance(detail, str):
        try:
            detail = json.dumps(detail)
        except (TypeError, ValueError):
            detail = str(detail)
    status = getattr(e, "status_code", None)
    prefix = f"HTTP {status}: " if status else f"{type(e).__name__}: "
    return (prefix + detail)[:300]


def _instruction(message: dict) -> str:
    c = message.get("content")
    if isinstance(c, str):
        return c
    return "\n".join(p.get("text", "") for p in c or [] if isinstance(p, dict) and p.get("type") == "text")


async def _complete_chunked(body: dict, long_parts: list, tmp: list[Path], progress: dict | None = None) -> dict:
    if len(long_parts) > 1:
        raise HTTPException(400, "chunking handles one long audio or video part per request; "
                                 f"this request has {len(long_parts)}. Send them as separate requests.")
    mi, pi, kind, path, seconds = long_parts[0]
    mode = _chunk_mode(body)
    instruction = _instruction(body["messages"][mi])
    if mode == "auto":
        mode = "concat" if re.search(r"transcri|verbatim|word for word|caption|subtitle", instruction, re.I) else "summarize"
    t0 = time.time()
    try:
        segments = await (asyncio.to_thread(_split_wav, path, tmp) if kind == "audio"
                          else asyncio.to_thread(_split_video, path, seconds, tmp))
    except MediaError as e:
        raise HTTPException(400, str(e))
    if len(segments) > MAX_CHUNKS:
        raise HTTPException(400, f"{kind} is {_ts(seconds)} long: {len(segments)} segments exceeds OMNI_MAX_CHUNKS={MAX_CHUNKS}")
    if progress is not None:
        progress.update(mode=mode, kind=kind, segments_total=len(segments), segments_done=0)
    # The video's soundtrack, cut at the SAME boundaries as the frames. It is extracted
    # once from the whole clip and sliced here rather than read back out of each segment file,
    # because what a segment file contains depends on which cutter handled it (`avconvert`
    # passthrough carries the audio track over, the OpenCV fallback re-encodes video only) —
    # slicing the source is the same answer whichever one ran. Each slice is at most
    # VIDEO_CHUNK_SECONDS, so the 399 s encoder ceiling cannot be reached from here.
    soundtrack, video_audio_state, video_audio_seconds = None, None, 0.0
    if kind == "video":
        if not _video_audio_enabled(body) or _has_audio_part(body["messages"][mi].get("content")):
            video_audio_state = "off"
        else:
            soundtrack, secs = await asyncio.to_thread(_video_soundtrack, path, tmp)
            video_audio_state = "attached" if soundtrack is not None else "none"
            video_audio_seconds = round(max(secs, 0.0), 2)
            if soundtrack is not None:
                _state["video_soundtracks_attached"] += 1   # one recording, however many slices
    base = {k: v for k, v in body.items() if k not in ("chunking", "stream")}
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    # One segment failing (an engine 500 on a bad cut, a dropped connection) used to abort the
    # whole recording and throw away every answer already paid for. Each failure is recorded
    # against its segment, the rest continue, and the stitched text says where the hole is.
    results, truncated, last_error = [], False, None

    def add_usage(resp):
        for k in usage:
            usage[k] += int((resp.get("usage") or {}).get(k) or 0)

    def marker(r):
        return (f"[segment {r['index'] + 1} of {len(segments)} "
                f"({_ts(r['start'])}–{_ts(r['end'])}) failed: {r['error']}]")

    for i, (start, end, piece) in enumerate(segments):
        messages = list(body["messages"])
        m = dict(messages[mi])
        content = list(m["content"])
        slice_seconds = 0.0
        if kind == "audio":
            content[pi] = {"type": "input_audio", "input_audio": {"data": base64.b64encode(piece.read_bytes()).decode(), "format": "wav"}}
        else:
            content[pi] = {"type": "video_url", "video_url": {"url": piece.resolve().as_uri()}}
            if soundtrack is not None:
                cut = await asyncio.to_thread(_slice_wav, soundtrack, start, end, tmp)
                if cut is not None:
                    # An audio_url part, not raw base64: `_normalize_part` then runs this slice
                    # through `_engine_audio_part` like every other clip, so the 16 kHz rule and
                    # the <unk> length rule apply per segment. Its presence also tells
                    # `_with_video_soundtracks` this message is already served.
                    content.insert(pi + 1, {"type": "audio_url", "audio_url": {"url": cut.resolve().as_uri()}})
                    slice_seconds = round(_wav_file_seconds(cut), 2)
                    # What the slice is, said in the user turn like an unchunked video's;
                    # the segment's time range is in the system note below.
                    content = _with_media_note(content, VIDEO_AUDIO_NOTE)
        m["content"] = content
        messages[mi] = m
        note = (f"The {kind} in this request is segment {i + 1} of {len(segments)} of one longer recording "
                f"({_ts(seconds)} in total), covering {_ts(start)}–{_ts(end)}"
                + (", and so does its soundtrack" if slice_seconds else "")
                + ". Respond for this segment only; "
                + ("the segments' responses are joined in order afterwards." if mode == "concat"
                   else "a final step combines the responses for all segments."))
        record = {"index": i, "start": round(start, 2), "end": round(end, 2),
                  "content": "", "finish_reason": None, "usage": None, "error": None,
                  "audio_seconds": slice_seconds}
        try:
            resp = await _engine_complete({**base, "messages": _with_note(messages, note)})
        except (HTTPException, httpx.HTTPError) as e:
            last_error = e
            record["error"] = _error_text(e)
            logger.warning("chunked %s segment %d/%d (%s-%s) failed: %s",
                           kind, i + 1, len(segments), _ts(start), _ts(end), record["error"])
        else:
            add_usage(resp)
            choice = (resp.get("choices") or [{}])[0]
            record["finish_reason"] = choice.get("finish_reason")
            record["content"] = ((choice.get("message") or {}).get("content") or "").strip()
            record["usage"] = resp.get("usage")
            truncated = truncated or record["finish_reason"] == "length"
        results.append(record)
        # A chunked request is minutes of engine calls with no traffic through `_acquire`
        # between them; without this the idle unloader on the replica instance could decide
        # the box is idle and pull the weights out mid-recording.
        _state["last_request"] = time.time()
        if progress is not None:
            progress["segments_done"] = i + 1

    failed = [r for r in results if r["error"]]
    if len(failed) == len(results):
        raise last_error   # nothing came back at all: the caller gets the original failure

    if mode == "concat":
        final = "\n\n".join(f"[{_ts(r['start'])}–{_ts(r['end'])}]\n{r['content'] or marker(r)}" for r in results)
    else:
        system = next((_instruction(m) for m in body["messages"] if isinstance(m, dict) and m.get("role") == "system"), "")
        combined = "\n\n".join(f"[Segment {r['index'] + 1}, {_ts(r['start'])}–{_ts(r['end'])}]\n{r['content'] or marker(r)}"
                               for r in results)
        reduce_messages = [
            {"role": "system", "content": (system + "\n\n" if system else "") +
             f"A long {kind} ({_ts(seconds)}) was split into {len(results)} consecutive segments and the request "
             "below was answered for each segment separately. Using only those per-segment answers, give the "
             "single answer to the request for the whole recording. Do not mention segments unless timing matters."},
            {"role": "user", "content": f"Request: {instruction}\n\nPer-segment answers:\n\n{combined}"},
        ]
        resp = await _engine_complete({**base, "messages": reduce_messages})
        add_usage(resp)
        choice = (resp.get("choices") or [{}])[0]
        truncated = truncated or choice.get("finish_reason") == "length"
        final = ((choice.get("message") or {}).get("content") or "").strip()
        if failed:   # the answer itself cannot carry the hole; say so under it, once per gap
            final = "\n\n".join([final] + [marker(r) for r in failed]) if final else "\n".join(marker(r) for r in failed)
    _state["chunked"] += 1
    # Likewise the sampling floors: `base` carries the caller's sampling and `sampling_floors`, so every
    # segment and the summarize step went out under the same floors, which `_sampling_report` reports.
    usage[SAMPLING_FIELD] = _sampling_report(body)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
        "model": SERVED_NAME,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": final},
                     "finish_reason": "length" if truncated else "stop"}],
        "usage": usage,
        "chunking": {"mode": mode, "kind": kind, "media_seconds": round(seconds, 1), "segments": results,
                     "segments_failed": len(failed), "wall_seconds": round(time.time() - t0, 1),
                     # What each video segment was given of the soundtrack; per segment,
                     # `audio_seconds` above. Absent for an audio recording, which is all sound.
                     **({"video_audio": video_audio_state, "video_audio_seconds": video_audio_seconds}
                        if video_audio_state else {})},
    }


async def _sse_from_completion(result: dict):
    """A finished completion as an OpenAI stream: one content delta, a finish chunk, [DONE]."""
    head = {"id": result["id"], "object": "chat.completion.chunk", "created": result["created"], "model": SERVED_NAME}
    content = result["choices"][0]["message"]["content"]
    yield "data: " + json.dumps({**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}]}) + "\n\n"
    yield "data: " + json.dumps({**head, "choices": [{"index": 0, "delta": {}, "finish_reason": result["choices"][0]["finish_reason"]}],
                                 "usage": result["usage"], "chunking": result["chunking"]}) + "\n\n"
    yield "data: [DONE]\n\n"


SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


async def _chunked_stream(body: dict, long_parts: list, tmp: list[Path]):
    """A chunked request that asked for `stream: true`.

    Nothing can be streamed until every segment is answered and stitched, and that is
    minutes for a long recording — far past the point where Cloudflare (100 s idle) or any
    proxy in between drops the connection. So the segments run as a task while this generator
    emits an SSE comment every SSE_KEEPALIVE_S; comments are ignored by every SSE client and
    cost one line. The finished completion is then replayed as the usual single delta.
    """
    task = asyncio.create_task(_complete_chunked(body, long_parts, tmp))
    result, error = None, None
    try:
        while True:
            done, _pending = await asyncio.wait({task}, timeout=SSE_KEEPALIVE_S)
            if done:
                break
            yield ": keepalive\n\n"
        result = task.result()
    except Exception as e:  # noqa: BLE001 - the 200 is already sent; the failure goes in-band
        error = e
    finally:
        # Also covers the client hanging up (GeneratorExit / CancelledError): the segments are
        # cancelled and their temp files go, instead of running on for a caller that has left.
        if not task.done():
            task.cancel()
        _cleanup(tmp)
    if error is not None:
        detail = getattr(error, "detail", None)
        yield "data: " + json.dumps({"error": {"message": detail if isinstance(detail, str) else (detail or str(error)),
                                               "type": type(error).__name__,
                                               "code": getattr(error, "status_code", 500)}}) + "\n\n"
        yield "data: [DONE]\n\n"
        return
    async for chunk in _sse_from_completion(result):
        yield chunk


# ---------------------------------------------------------------- cold standby


def _busy() -> bool:
    """Anything in flight, queued, or sitting in the job table waiting to run."""
    return bool(_state["inflight"] or _state["queued"]
                or any(j["status"] in ("queued", "running") for j in _jobs.values()))


def _idle_enough() -> bool:
    return not _busy() and time.time() - _state["last_request"] >= ENGINE_IDLE_UNLOAD_S


async def _idle_unload_once() -> bool:
    """One pass of the idle unloader. True when the engine's weights were actually unloaded.

    The health probe awaits — up to two attempts of ENGINE_PROBE_TIMEOUT_S — and a request can
    arrive while it is in flight. Everything is therefore re-checked after it, and `_unloading`
    is held across the POST so `_acquire` cannot hand out a permit into the gap.
    """
    if not _idle_enough():
        return False
    h = await _engine_health()
    if not (h and h.get("loaded_model")):
        return False
    if not _idle_enough():   # traffic arrived while the probe was in flight: leave it loaded
        return False
    _unloading.set()
    try:
        if _busy():          # a request that slipped in between the re-check and the flag
            return False
        r = await _client.post(f"{ENGINE_URL}/unload", timeout=120.0)
        if 200 <= r.status_code < 300:
            _state["unloads"] += 1
            return True
        logger.warning("idle unload refused by the engine: HTTP %s %s", r.status_code, r.text[:200])
    except httpx.HTTPError as e:
        logger.warning("idle unload failed: %s: %s", type(e).__name__, e)
    finally:
        _unloading.clear()
    return False


async def _idle_unloader():
    """Unload the engine's weights after ENGINE_IDLE_UNLOAD_S without traffic; the next request
    reloads them (mlx_vlm.server loads the model named in the request on demand)."""
    while True:
        await asyncio.sleep(30)
        try:
            await _idle_unload_once()
        except Exception as e:  # noqa: BLE001 - this task is the replica's whole memory story
            logger.warning("idle unloader pass failed: %s: %s", type(e).__name__, e)


@app.on_event("startup")
async def _start_background_tasks():
    if ENGINE_MODEL:   # else read on the first request, from the engine's loaded_model
        logger.info("chat template reasoning_effort set: %s (default valve: %s)",
                    _template_efforts(ENGINE_MODEL) or "not enforced", REASONING_EFFORT_DEFAULT)
    if ENGINE_IDLE_UNLOAD_S > 0:
        asyncio.create_task(_idle_unloader())


# ---------------------------------------------------------------- routes


@app.get("/health")
async def health():
    h = await _engine_health()
    return {
        "status": "ok",
        "engine": "up" if h else "down",
        "engine_loaded": bool((h or {}).get("loaded_model")),
        "engine_model": (h or {}).get("loaded_model") or _state["engine_model"],
        "model": SERVED_NAME,
        # sha256 of the main.py bytes this process imported (SOURCE_SHA above): equal to the repo file's sha256
        # means the live adapter serves the checked-out code; anything else means a pending kickstart.
        "source_sha": SOURCE_SHA,
        "context_ceiling": MAX_CONTEXT,
        "min_answer_tokens": MIN_ANSWER_TOKENS, "max_tokens_clamped": _state["max_tokens_clamped"],
        "audio_max_seconds": AUDIO_MAX_SECONDS,
        "chunking": ({"default": "auto", "audio_chunk_seconds": AUDIO_CHUNK_SECONDS,
                      "video_max_seconds": VIDEO_MAX_SECONDS, "video_chunk_seconds": VIDEO_CHUNK_SECONDS,
                      "max_chunks": MAX_CHUNKS, "requests_chunked": _state["chunked"]} if CHUNKING_ENABLED else None),
        "idle_unload_s": ENGINE_IDLE_UNLOAD_S or None, "unloads": _state["unloads"],
        "engine_peak_memory_gb": _state["engine_peak_memory_gb"],
        "engine_peak_memory_gb_max": _state["engine_peak_memory_gb_max"],
        "engine_probe_ms": _state["engine_probe_ms"],
        "engine_probe_failures": _state["engine_probe_failures"],
        "engine_probe_error": _state["engine_probe_error"],
        "engine_probe_error_at": _state["engine_probe_error_at"],
        "inflight": _state["inflight"], "queued": _state["queued"],
        "served": _state["served"], "errors": _state["errors"],
        "unk_floods": _state["unk_floods"], "unk_flood_retries_ok": _state["unk_flood_retries_ok"],
        # Video soundtracks extracted and sent beside the frames (the design review);
        # null here means this instance sends frames only: `video_audio` "off", `video_audio_reason`
        # says why (OMNI_VIDEO_AUDIO, or auto from the engine model's model_type; module docstring).
        "video_soundtracks_attached": _state["video_soundtracks_attached"] if VIDEO_AUDIO_ENABLED else None,
        "video_audio": "on" if VIDEO_AUDIO_ENABLED else "off", "video_audio_reason": VIDEO_AUDIO_REASON,
        "reasoning_effort": _reasoning_effort_report(_state["engine_model"] or (h or {}).get("loaded_model")),
        # The loop guard (the design review): the valve, the re-ask's sampling, the detector's floors,
        # and per answer: loops seen, re-asks that came back clean, answers cut to one cycle, streams cut.
        "loop_guard": {"enabled": LOOP_GUARD_ENABLED, "retry_temperature": LOOP_GUARD_RETRY_TEMPERATURE,
                       "repetition_penalty": LOOP_GUARD_REPETITION_PENALTY,
                       "repetition_context_size": LOOP_GUARD_REPETITION_CONTEXT,
                       "min_chars": LOOP_GUARD_MIN_CHARS, "min_period_chars": LOOP_GUARD_MIN_PERIOD_CHARS,
                       "max_period_chars": LOOP_GUARD_MAX_PERIOD_CHARS,
                       "detections": _state["loop_guard_detections"], "retries_ok": _state["loop_guard_retries_ok"],
                       "truncated": _state["loop_guard_truncated"], "stream_cuts": _state["loop_guard_stream_cuts"]},
        # The sampling floors (the design review): the valve and the floors, and per engine call:
        # temperatures raised to the floor, default penalties added, requests that said `sampling_floors: "off"`
        # over the valve.
        "sampling_floors": {"enabled": SAMPLING_FLOORS_ENABLED, "temperature_floor": SAMPLING_TEMPERATURE_FLOOR,
                            "repetition_penalty": SAMPLING_REPETITION_PENALTY,
                            "repetition_context_size": SAMPLING_REPETITION_CONTEXT,
                            "applied_temperature": _state["sampling_floors_temperature"],
                            "applied_penalty": _state["sampling_floors_penalty"],
                            "overridden": _state["sampling_floors_overridden"]},
        "jobs": {k: sum(1 for j in _jobs.values() if j["status"] == k) for k in ("queued", "running", "done", "error")},
    }


@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [{
        "id": SERVED_NAME, "object": "model", "owned_by": OWNED_BY,
        "description": MODEL_DESCRIPTION,
    }]}


async def _acquire():
    if _state["queued"] >= MAX_QUEUE:
        raise HTTPException(503, f"omni busy: {_state['inflight']} in flight, {_state['queued']} queued")
    _state["queued"] += 1
    try:
        # Never take a permit while the idle unloader is posting /unload: the request would
        # reach the engine exactly as its weights go away. The unload POST is short, and a
        # cold reload costs ~5 s anyway, so polling at 50 ms is far below the noise.
        while _unloading.is_set():
            await asyncio.sleep(0.05)
        await _sem.acquire()
    finally:
        _state["queued"] -= 1
    _state["inflight"] += 1


def _release():
    _state["inflight"] -= 1
    _sem.release()


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    headers = getattr(request, "headers", None) or {}
    body = _with_header_sampling_floors(await request.json(), headers)
    _loop_guard_on(body)   # a bad `loop_guard` is a 400 here, before any media is fetched
    _sampling_floors_on(body)   # likewise a bad `sampling_floors`
    tmp: list[Path] = []
    _state["last_request"] = time.time()
    try:
        body, long_parts = await _plan_chunks(body, tmp)
        if long_parts:
            if body.get("stream"):
                # The generator owns `tmp` from here: it runs the segments, keeps the connection
                # alive with SSE comments while they run, and cleans up in its own finally.
                return StreamingResponse(_chunked_stream(body, long_parts, tmp), media_type="text/event-stream",
                                         headers={**SSE_HEADERS,
                                                  LOOP_GUARD_HEADER: "on" if _loop_guard_on(body) else "off",
                                                  SAMPLING_FLOORS_HEADER: "on" if _sampling_floors_on(body) else "off"})
            try:
                result = await _complete_chunked(body, long_parts, tmp)
            finally:
                _cleanup(tmp)   # the segments are consumed
            return JSONResponse(result, headers={LOOP_GUARD_HEADER: "on" if _loop_guard_on(body) else "off",
                                                 SAMPLING_FLOORS_HEADER: "on" if _sampling_floors_on(body) else "off"})
    except MediaError as e:
        _cleanup(tmp)
        raise HTTPException(400, str(e))
    except BaseException:
        _cleanup(tmp)
        raise
    prep = AudioPrep()
    try:
        engine_body = await _normalize_body(body, tmp, prep)
    except MediaError as e:
        _cleanup(tmp)
        raise HTTPException(400, str(e))
    except BaseException:
        # _normalize_body also raises HTTPException (unknown model, prompt over the context
        # ceiling) — after media may already have been fetched to disk. Without this the
        # temp files leak for the life of the process.
        _cleanup(tmp)
        raise
    try:
        await _acquire()
    except BaseException:
        _cleanup(tmp)   # 503 backpressure must not leak the fetched media either
        raise
    stream = bool(engine_body.get("stream"))
    # The permit and the temp files are this function's until the streaming generator below is
    # actually handed to Starlette. Every earlier exit on the streaming branch — an engine 4xx,
    # `_client.send` raising — used to return without releasing either: one permit of four gone
    # for the life of the process, and four such errors wedged the endpoint for good.
    handed_off = False
    try:
        if not stream:
            status, payload = await _post_engine(engine_body)
            if status >= 400:
                _state["errors"] += 1
            else:
                # Never hand back an answer that is only "<unk>" markup: one padded
                # retry, then a 502. Raising here leaves the permit and the temp files to the
                # `finally` below, like every other failure on this path.
                payload = await _guard_unk_flood(payload, body, tmp, prep.sample_counts)
                # Never hand back a sentence loop run to max_tokens: one re-ask, else cut to one cycle.
                payload = await _guard_loop(payload, body, tmp, prep)
                _state["served"] += 1
                _note_peak_memory(payload)
                payload = _with_sampling_report(_with_clamp_report(_with_media_report(
                    _with_loop_guard_report(payload, prep), prep), prep), prep)
            return JSONResponse(status_code=status, content=_rename_model(payload), headers=_report_headers(prep))

        try:
            req = _client.build_request("POST", f"{ENGINE_URL}/v1/chat/completions", json=engine_body)
            resp = await _client.send(req, stream=True)
        except httpx.HTTPError as e:
            _state["errors"] += 1
            raise HTTPException(502, f"engine error: {e}")
        if resp.status_code >= 400:
            text = (await resp.aread()).decode(errors="replace")
            await resp.aclose()
            _state["errors"] += 1
            try:
                return JSONResponse(status_code=resp.status_code, content=json.loads(text),
                                    headers=_report_headers(prep))
            except ValueError:
                return JSONResponse(status_code=resp.status_code, content={"error": text[:500]},
                                    headers=_report_headers(prep))

        async def gen():
            # The <unk>-flood guard on the streamed path. The whole stream is never
            # buffered: only the first UNK_STREAM_PROBE_CHARS of assistant text are held back
            # (~12 flood tokens), which is all it takes to recognise 2,048 identical ones. They
            # are then flushed untouched, or — if they are a flood — dropped and replaced by a
            # padded retry, which is possible only because nothing has reached the client yet.
            # Past that prefix nothing can be taken back, so a flood that starts with real text
            # (thinking mode, say) is not caught here; `_safe_audio_length` is what makes that
            # case not happen, and the non-streaming path carries the full check.
            held, probe, decided, media = [], [], False, _media_report(prep)
            clamp, sampling = prep.max_tokens_clamped, prep.sampling
            # The loop guard on the streamed path: the delivered text is re-checked every
            # LOOP_GUARD_STREAM_CHECK_CHARS for a tail of LOOP_GUARD_STREAM_BLOCKS equal blocks (three: the finish
            # reason is unknown until the end, so a chorus sung twice must pass), and on a loop the engine is stopped
            # and the stream ended with finish_reason "stop". What was already delivered - the cycle once or twice - cannot be retracted;
            # holding the stream back far enough to retry would cost every answer its first-token latency.
            loop_on, delivered, since_check, head = prep.loop_guard_enabled, [], 0, {}
            try:
                async for line in resp.aiter_lines():
                    delta = ""
                    if line.startswith("data:"):
                        raw = line[5:].strip()
                        if raw and raw != "[DONE]":
                            try:
                                obj = json.loads(raw)
                            except ValueError:
                                obj = None
                            if obj is not None:
                                obj = _rename_model(obj)
                                if media:   # on the first chunk only: what the model was given
                                    obj["media"], media = media, None
                                if clamp and isinstance(obj.get("usage"), dict):   # the usage chunk
                                    obj["usage"]["max_tokens_clamped"] = clamp
                                if sampling and isinstance(obj.get("usage"), dict):   # likewise
                                    obj["usage"][SAMPLING_FIELD] = sampling
                                line = "data: " + json.dumps(obj)
                                delta = _delta_text(obj)
                                head = {k: obj[k] for k in ("id", "created") if k in obj} or head
                    if delta:
                        delivered.append(delta)
                        since_check += len(delta)
                    if decided:
                        yield line + "\n"
                        if loop_on and since_check >= LOOP_GUARD_STREAM_CHECK_CHARS:
                            since_check = 0
                            so_far = "".join(delivered)
                            period = _loop_period(so_far, LOOP_GUARD_STREAM_BLOCKS)
                            if period is not None:
                                await resp.aclose()   # stop the engine generating more of the cycle
                                _state["loop_guard_detections"] += 1
                                _state["loop_guard_stream_cuts"] += 1
                                prep.loop_guard = {"detected": True, "action": "stream_cut", "period_chars": period,
                                                   "delivered_chars": len(so_far)}
                                logger.warning("loop guard: streamed answer is a repetition loop (period %d after "
                                               "%d delivered chars); ending the stream", period, len(so_far))
                                usage = {LOOP_GUARD_FIELD: prep.loop_guard}
                                if clamp:
                                    usage["max_tokens_clamped"] = clamp
                                if sampling:
                                    usage[SAMPLING_FIELD] = sampling
                                final = {"id": head.get("id") or f"chatcmpl-{uuid.uuid4().hex}",
                                         "object": "chat.completion.chunk",
                                         "created": head.get("created") or int(time.time()), "model": SERVED_NAME,
                                         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                         "usage": usage}
                                yield "data: " + json.dumps(final) + "\n\n"
                                yield "data: [DONE]\n\n"
                                _state["served"] += 1
                                return
                        continue
                    held.append(line + "\n")
                    if delta:
                        probe.append(delta)
                    if sum(len(x) for x in probe) < UNK_STREAM_PROBE_CHARS:
                        continue
                    decided = True
                    if _is_unk_flood("".join(probe)):
                        await resp.aclose()   # stop the engine generating markup we will discard
                        async for frame in _stream_unk_recovery(body, tmp, prep.sample_counts):
                            yield frame
                        return
                    for out in held:
                        yield out
                    held.clear()
                if not decided:          # the answer ended inside the probe window
                    if _is_unk_flood("".join(probe)):
                        async for frame in _stream_unk_recovery(body, tmp, prep.sample_counts):
                            yield frame
                        return
                    for out in held:
                        yield out
                    held.clear()
                _state["served"] += 1
            finally:
                await resp.aclose()
                _release(); _cleanup(tmp)

        handed_off = True   # gen()'s finally owns the permit and the temp files from here
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={**SSE_HEADERS, **_report_headers(prep)})
    finally:
        if not handed_off:
            _release(); _cleanup(tmp)


# ---------------------------------------------------------------- async jobs


def _expire_jobs():
    now = time.time()
    for jid in [j for j, v in _jobs.items() if v["status"] in ("done", "error") and now - v["finished"] > JOB_TTL_S]:
        del _jobs[jid]


async def _run_job(jid: str, body: dict):
    job = _jobs[jid]
    tmp: list[Path] = []
    try:
        body, long_parts = await _plan_chunks({**body, "stream": False}, tmp)
        if long_parts:
            job["status"] = "running"; job["started"] = time.time(); job["progress"] = {}
            job["result"] = await _complete_chunked(body, long_parts, tmp, progress=job["progress"])
            job["status"] = "done"
            return
        prep = AudioPrep()
        engine_body = await _normalize_body({**body, "stream": False}, tmp, prep)
        await _acquire()
        job["status"] = "running"; job["started"] = time.time()
        try:
            status, payload = await _post_engine(engine_body)
            if status >= 400:
                raise RuntimeError(f"engine HTTP {status}: {json.dumps(payload)[:500]}")
            # A job is polled, not streamed, so it gets the full guard: one padded retry, then
            # the job fails with the 502 detail rather than storing "<unk>" as its result.
            payload = await _guard_unk_flood(payload, {**body, "stream": False}, tmp,
                                             prep.sample_counts)
            payload = await _guard_loop(payload, {**body, "stream": False}, tmp, prep)
            _note_peak_memory(payload)
            payload = _with_sampling_report(_with_clamp_report(_with_media_report(
                _with_loop_guard_report(payload, prep), prep), prep), prep)
            job["result"] = _rename_model(payload); job["status"] = "done"; _state["served"] += 1
        finally:
            _release()
    except Exception as e:  # noqa: BLE001
        # Anything narrower leaves the job `running` for ever on the one failure nobody listed
        # (a TypeError in the media path, an AttributeError after an upstream change): the
        # caller polls a job that will never finish, and the queue slot is never freed.
        detail = getattr(e, "detail", None)
        job["status"] = "error"
        job["error"] = {"type": type(e).__name__, "detail": detail if detail is not None else str(e)}
        _state["errors"] += 1
        logger.warning("job %s failed: %s: %s", jid, type(e).__name__, e)
    finally:
        job["finished"] = time.time(); _cleanup(tmp)


@app.post("/v1/jobs", status_code=202)
async def submit_job(request: Request):
    _expire_jobs()
    headers = getattr(request, "headers", None) or {}
    body = _with_header_sampling_floors(await request.json(), headers)
    _loop_guard_on(body)   # a bad `loop_guard` is a 400 at submission, not a failed job
    _sampling_floors_on(body)   # likewise a bad `sampling_floors`
    if body.get("model") != SERVED_NAME:
        raise HTTPException(404, f"unknown model {body.get('model')!r}")
    # Admission control, the same cap the synchronous path enforces. Without it /v1/jobs
    # accepted an unbounded number of jobs: each one is a task holding its media on disk,
    # waiting on the same MAX_INFLIGHT permits, and a client that polls nothing can fill the
    # disk and the job table with work that will not start for hours.
    active = sum(1 for j in _jobs.values() if j["status"] in ("queued", "running"))
    if active >= MAX_QUEUE:
        raise HTTPException(503, f"job queue full: {active} of {MAX_QUEUE} jobs are queued or running "
                                 f"(OMNI_MAX_QUEUE={MAX_QUEUE}). Poll the jobs you have; retry when one finishes.")
    _state["last_request"] = time.time()
    jid = uuid.uuid4().hex
    _jobs[jid] = {"id": jid, "status": "queued", "created": time.time(), "result": None, "error": None}
    asyncio.create_task(_run_job(jid, body))
    return {"id": jid, "status": "queued", "poll": f"/v1/jobs/{jid}"}


@app.get("/v1/jobs/{jid}")
async def get_job(jid: str):
    job = _jobs.get(jid)
    if not job:
        raise HTTPException(404, "no such job (expired after %ds?)" % JOB_TTL_S)
    return job


@app.get("/v1/jobs")
async def list_jobs():
    _expire_jobs()
    return {"data": [{k: v for k, v in j.items() if k != "result"} for j in _jobs.values()]}

"""Shared fixtures and helpers for Box 3 tests.


Service topology on this box (the design review):
  0.0.0.0:8001   omni adapter  (box3/adapter/main.py) — the contract endpoint
  127.0.0.1:8002 mlx_vlm.server (engine)              — localhost only
"""
import base64
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BOX3_DIR = REPO_ROOT / "box3"
MEASUREMENTS_FILE = BOX3_DIR / "measurements.json"

BOX3_HOME = Path(os.environ.get("BOX3_HOME", Path.home() / "AI" / "box3"))
MEDIA_DIR = BOX3_HOME / "media"
MODEL_REPO = os.environ.get(
    "OMNI_MODEL_REPO", "mlx-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit"
)
MODEL_DIR = BOX3_HOME / "models" / MODEL_REPO.split("/")[-1]

OMNI_URL = os.environ.get("OMNI_URL", "http://127.0.0.1:8001")
ENGINE_URL = os.environ.get("ENGINE_URL", "http://127.0.0.1:8002")
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://box2:4000")
PRIMARY_URL = os.environ.get("PRIMARY_URL", "http://box1:8000")
REPLICA_URL = os.environ.get("REPLICA_URL", "http://127.0.0.1:8003")
REPLICA_ENGINE_URL = os.environ.get("REPLICA_ENGINE_URL", "http://127.0.0.1:8004")
REPLICA_MODEL_DIR = BOX3_HOME / "models" / "Qwen3.8-27B-4bit"
REPLICA_ENGINE_PROC_PATTERN = "engine.py.*--port 8004"

# ---------------------------------------------------------------- gateway auth
#
# Box 2's LiteLLM gateway rejects every keyless call with
# 401 "Authentication Error, No api key passed in." — so anything addressed to
# GATEWAY_URL has to carry a LiteLLM key. On Box 3 that key is a scoped virtual key
# minted by Box 2 (alias `box3-tests`): it authenticates every /v1 route these tests
# use, but not LiteLLM's admin routes (/model/new, /key/*). The variable name
# LITELLM_MASTER_KEY is kept for compatibility. Nothing else on the fleet wants a key:
# the adapter, the engine, the replica and Box 1 check no key by design.
# The key is never printed, logged or written to measurements.json.

GATEWAY_ENV_FILE = BOX3_HOME / "gateway.env"
GATEWAY_KEY_NAMES = ("LITELLM_MASTER_KEY", "LITELLM_API_KEY", "LITELLM_KEY", "MASTER_KEY")


def gateway_key():
    """The LiteLLM key for Box 2's gateway, or None when this box does not hold one.

    On Box 3 this is a scoped virtual key minted by Box 2 (alias `box3-tests`), valid on
    every /v1 route these tests use and not on LiteLLM's admin routes; the variable name
    LITELLM_MASTER_KEY is kept for compatibility.

    $LITELLM_MASTER_KEY wins. Otherwise parse GATEWAY_ENV_FILE (default
    ~/AI/box3/gateway.env, moved by $BOX3_HOME): `KEY=value` lines, `#` comments,
    an optional `export ` prefix, surrounding quotes stripped. A file holding a
    single bare line (a pasted key with no `=`) is accepted as that key.
    """
    key = (os.environ.get("LITELLM_MASTER_KEY") or "").strip()
    if key:
        return key
    try:
        text = GATEWAY_ENV_FILE.read_text()
    except OSError:
        return None
    bare = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            bare.append(line.strip('"').strip("'"))
            continue
        name, value = line.split("=", 1)
        if name.strip() in GATEWAY_KEY_NAMES:
            value = value.strip().strip('"').strip("'")
            if value:
                return value
    return bare[0] if len(bare) == 1 and bare[0] else None


def _auth_headers(url):
    """Bearer header for GATEWAY_URL requests only; {} for every other host."""
    if not url.startswith(GATEWAY_URL):
        return {}
    key = gateway_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


# ---------------------------------------------------------------- helpers


def http_json(url, payload=None, timeout=60, headers=None):
    """GET (payload=None) or POST json; returns parsed body or raises."""
    data = json.dumps(payload).encode() if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if data else {}
    hdrs.update(_auth_headers(url))
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def http_status(url, payload=None, timeout=60, headers=None):
    """Like http_json but returns (status, body) and never raises on HTTP errors."""
    data = json.dumps(payload).encode() if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if data else {}
    hdrs.update(_auth_headers(url))
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            body = json.loads(body)
        except ValueError:
            pass
        return e.code, body


def reachable(host, port, timeout=3):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def service_up(url, timeout=5):
    try:
        urllib.request.urlopen(
            urllib.request.Request(url, headers=_auth_headers(url)), timeout=timeout
        )
        return True
    except urllib.error.HTTPError:
        return True  # server answered, status irrelevant here
    except OSError:
        return False


def sh(*args, timeout=60):
    return subprocess.run(
        list(args), capture_output=True, text=True, check=True, timeout=timeout
    ).stdout.strip()


def sysctl(key):
    return sh("sysctl", "-n", key)


def total_memory_gb():
    return int(sysctl("hw.memsize")) / 1024**3


def free_memory_gb():
    """Free + inactive + speculative pages — what macOS can hand to a new
    allocation without swapping. `vm_stat` reports 16 KiB pages on Apple Silicon."""
    out = sh("vm_stat")
    page = 16384
    for tok in out.splitlines()[0].split():
        if tok.isdigit():
            page = int(tok)
    vals = {}
    for line in out.splitlines()[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = int(v.strip().rstrip("."))
    pages = (
        vals.get("Pages free", 0)
        + vals.get("Pages inactive", 0)
        + vals.get("Pages speculative", 0)
        + vals.get("Pages purgeable", 0)
    )
    return pages * page / 1024**3


# The omni engine, spelled like REPLICA_ENGINE_PROC_PATTERN: `engine.py` has to be in the
# command line, not just the port. A bare "--port 8002" also matched memguard, whose own argv
# carries `--pattern engine.py.*--port 8002`, so the guard's RSS was added to every reading.
ENGINE_PROC_PATTERN = "engine.py.*--port 8002"  # engine.py / mlx_vlm.server

# A process that merely *names* an engine on its command line is not that engine: memguard is
# started with `--pattern <engine regex>` arguments (box3/scripts/memguard.py). Never count it.
PROC_MATCH_EXCLUDE = re.compile(r"memguard|--pattern")


def _pids_matching(pattern):
    try:
        rx = re.compile(pattern)
    except re.error:
        rx = re.compile(re.escape(pattern))
    out = subprocess.run(["ps", "-axo", "pid,command"], capture_output=True, text=True).stdout
    pids = []
    for line in out.splitlines()[1:]:
        pid, _, cmd = line.strip().partition(" ")
        if rx.search(cmd) and "memguard" not in cmd and pid.isdigit():
            pids.append(int(pid))
    return pids


def process_footprint_gb(pattern):
    """Physical footprint (GB) summed over processes whose command line matches pattern.

    """
    total_mb = 0.0
    for pid in _pids_matching(pattern):
        try:
            out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True,
                                 timeout=20).stdout
        except (OSError, subprocess.TimeoutExpired):
            out = ""
        m = re.search(r"^\s*phys_footprint:\s+([\d.]+)\s*(B|KB|MB|GB)\b", out, re.M)
        if not m:
            return process_rss_gb(pattern)
        total_mb += float(m.group(1)) * {"B": 1 / 2**20, "KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)]
    return total_mb / 1024


def process_rss_gb(pattern):
    """Resident set (GB) summed over processes whose command line matches pattern.

    `pattern` is a regular expression searched in the command line — a plain substring
    such as "--port 8004" is still a valid one, so older call sites are unchanged — and
    the memory guard is excluded, since it quotes the engine patterns in its own argv.
    """
    try:
        rx = re.compile(pattern)
    except re.error:
        rx = re.compile(re.escape(pattern))
    out = subprocess.run(["ps", "-axo", "rss,command"], capture_output=True, text=True).stdout
    total_kb = 0
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        command = parts[1]
        if PROC_MATCH_EXCLUDE.search(command):
            continue
        if rx.search(command):
            total_kb += int(parts[0])
    return total_kb / 1024**2


# ---------------------------------------------------------------- live code vs repo code

ADAPTER_MAIN_PY = BOX3_DIR / "adapter" / "main.py"
ADAPTER_OLD_CODE_REASON = "adapter running older code; restart to enable"


def adapter_process_start_epoch(port=8001):
    """Wall-clock start time of the uvicorn adapter serving `port`, or None if not found."""
    out = subprocess.run(["ps", "-axo", "lstart,command"], capture_output=True, text=True).stdout
    for line in out.splitlines()[1:]:
        if "main:app" not in line or f"--port {port}" not in line:
            continue
        lstart = line[:24].strip()
        try:
            return time.mktime(time.strptime(lstart, "%a %b %d %H:%M:%S %Y"))
        except ValueError:
            return None
    return None


def repo_adapter_source_sha():
    """sha256 of the checked-out box3/adapter/main.py."""
    return hashlib.sha256(ADAPTER_MAIN_PY.read_bytes()).hexdigest()


def adapter_source_sha(port=8001, timeout=10):
    try:
        h = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout))
    except Exception:
        return None
    sha = h.get("source_sha") if isinstance(h, dict) else None
    return sha if isinstance(sha, str) and sha else None


def adapter_running_current_code(port=8001):
    """True only when the live adapter on `port` reports the sha256 of the repo's main.py."""
    live = adapter_source_sha(port)
    return live is not None and live == repo_adapter_source_sha()


def record_measurement(key, value):
    data = {}
    if MEASUREMENTS_FILE.exists():
        data = json.loads(MEASUREMENTS_FILE.read_text())
    data[key] = value
    MEASUREMENTS_FILE.write_text(json.dumps(data, indent=2) + "\n")


def read_measurement(key, default=None):
    if MEASUREMENTS_FILE.exists():
        return json.loads(MEASUREMENTS_FILE.read_text()).get(key, default)
    return default


# ---------------------------------------------------------------- omni client


def chat(content, *, model="omni", max_tokens=256, timeout=600, thinking=False,
         url=None, stream=False, extra=None):
    """POST an OpenAI chat completion to the adapter. `content` is a string or a
    list of OpenAI content parts. Returns (response_json, elapsed_seconds)."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if extra:
        body.update(extra)
    t0 = time.time()
    resp = http_json(f"{url or OMNI_URL}/v1/chat/completions", body, timeout=timeout)
    return resp, time.time() - t0


def completion_text(resp):
    return (resp["choices"][0]["message"].get("content") or "").strip()


def peak_memory_gb(resp):
    """Engine-reported peak GPU allocation for the request (mx.get_peak_memory, GB).

    """
    return float((resp.get("timings") or {}).get("peak_memory") or 0.0)


def image_part(path):
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def audio_part(path):
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}


def video_part(path):
    """Local-file video reference (adapter also accepts http(s) URLs and data: URIs)."""
    return {"type": "video_url", "video_url": {"url": Path(path).resolve().as_uri()}}


# ---------------------------------------------------------------- test media
#
# Ground-truth fixtures are generated on this Mac with built-in tools so no
# binary blobs live in git and every assertion has a known answer:
#   audio: macOS `say` -> AIFF -> `afconvert` -> 16 kHz mono WAV
#   video: OpenCV VideoWriter (a dependency of mlx-vlm) draws a scripted scene
#   image: PIL draws a shape + word

SPOKEN_SENTENCE = "The quick brown fox jumps over the lazy dog near the river bank."


def make_audio_fixture(text=SPOKEN_SENTENCE, name="speech_en.wav", voice="Samantha"):
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    wav = MEDIA_DIR / name
    if wav.exists():
        return wav
    if shutil.which("say") is None:
        pytest.skip("macOS `say` is not available on this platform (the speech fixture is not cached here)")
    aiff = wav.with_suffix(".aiff")
    sh("say", "-v", voice, "-o", str(aiff), text)
    sh("afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav))
    aiff.unlink(missing_ok=True)
    return wav


def make_long_audio_fixture(minutes, name=None):
    """Concatenate the spoken sentence to roughly `minutes` of speech."""
    name = name or f"speech_{minutes}min.wav"
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    wav = MEDIA_DIR / name
    if wav.exists():
        return wav
    if shutil.which("say") is None:
        pytest.skip("macOS `say` is not available on this platform (the long speech fixture is not cached here)")
    # ~4 s per sentence at default rate -> 15 sentences/minute
    text = " ".join(
        f"Item {i + 1}. {SPOKEN_SENTENCE}" for i in range(int(minutes * 15))
    )
    aiff = wav.with_suffix(".aiff")
    sh("say", "-v", "Samantha", "-o", str(aiff), text, timeout=600)
    sh("afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav))
    aiff.unlink(missing_ok=True)
    return wav


# The speech encoder caps at 5000 relative positions and consumes 12.5 per second, so
# 400 s is the hard audio ceiling on this runtime regardless of the model card's 1 hour
# (the design review). The adapter rejects anything longer.
AUDIO_MAX_SECONDS = 399


def make_speech_fixture(seconds, name=None):
    """Synthesised speech trimmed to exactly `seconds` (16 kHz mono WAV).

    Trims the cached 10-minute fixture rather than re-synthesising, so boundary tests
    around the 400 s encoder limit are cheap and exactly reproducible.
    """
    import wave

    name = name or f"speech_{int(seconds)}s.wav"
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    wav = MEDIA_DIR / name
    if wav.exists():
        return wav
    src = make_long_audio_fixture(10)
    with wave.open(str(src)) as r:
        want = int(seconds * r.getframerate())
        assert r.getnframes() >= want, f"source fixture is shorter than {seconds}s"
        frames = r.readframes(want)
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(r.getnchannels())
            w.setsampwidth(r.getsampwidth())
            w.setframerate(r.getframerate())
            w.writeframes(frames)
    return wav


def make_image_fixture(name="red_circle_feiwa.png"):
    from PIL import Image, ImageDraw, ImageFont

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    png = MEDIA_DIR / name
    if png.exists():
        return png
    img = Image.new("RGB", (768, 512), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((80, 120, 380, 420), fill="red")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 96)
    except OSError:
        font = ImageFont.load_default()
    d.text((430, 200), "FEIWA", fill="black", font=font)
    img.save(png)
    return png


def make_video_fixture(seconds=8, fps=12, name=None, size=(640, 360)):
    """Scripted scene: a red ball rolls left->right on a white background, then
    the word FEIWA appears in the final third. Ground truth: red ball, moves
    left to right, text FEIWA."""
    import cv2
    import numpy as np

    name = name or f"red_ball_{seconds}s.mp4"
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    mp4 = MEDIA_DIR / name
    if mp4.exists():
        return mp4
    w, h = size
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = seconds * fps
    for i in range(n):
        frame = np.full((h, w, 3), 255, np.uint8)
        x = int(60 + (w - 120) * i / max(n - 1, 1))
        cv2.circle(frame, (x, h // 2), 45, (0, 0, 255), -1)  # BGR red
        if i > 2 * n // 3:
            cv2.putText(frame, "FEIWA", (w // 2 - 130, 80), cv2.FONT_HERSHEY_SIMPLEX,
                        2.2, (0, 0, 0), 5, cv2.LINE_AA)
        writer.write(frame)
    writer.release()
    return mp4


# ---------------------------------------------------------------- video WITH a soundtrack
#
# A video whose answer is in the SOUND, not the picture (the design review). There is
# no ffmpeg on this Mac and none is being installed, so the fixture is built with what the OS
# has: `say` writes the speech, numpy lays it out on a silent 16 kHz timeline at known offsets,
# `afconvert` encodes that as AAC, and box3/tests/mux_av.swift (AVFoundation, passthrough
# export) puts the track into a copy of a picture-only clip built by `make_video_fixture`.
# Cached under ~/AI/box3/media like every other fixture; nothing binary is committed.

MUX_SWIFT = Path(__file__).resolve().parent / "mux_av.swift"
# The words are only ever spoken, never drawn: an answer containing them came from the audio.
SPEECH_VIDEO_SENTENCE = "The secret words are pineapple lighthouse."
SPEECH_VIDEO_WORDS = ("pineapple", "lighthouse")
# For the chunked fixture: a different keyword late in the clip, inside the LAST segment, so an
# answer that names it can only have come from that segment's own slice of the soundtrack.
LATE_CUE_SENTENCE = "The late keyword is walrus."
LATE_CUE_WORD = "walrus"
EARLY_CUE_SENTENCE = "The early keyword is pineapple."
EARLY_CUE_WORD = "pineapple"
FILLER_SENTENCE = "The red ball keeps rolling across the screen."


def make_speech_timeline_wav(seconds, cues, name):
    """`cues` = [(offset_seconds, sentence)] spoken onto `seconds` of 16 kHz mono silence.

    Each distinct sentence is synthesised once with `say` and pasted at every offset it is
    listed at, so a five-minute timeline costs a handful of short `say` calls.
    """
    import tempfile
    import wave

    import numpy as np

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    out = MEDIA_DIR / name
    if out.exists():
        return out
    if shutil.which("say") is None:
        pytest.skip("macOS `say` is not available on this platform (the timeline wav is not cached here)")
    rate = 16000
    track = np.zeros(int(seconds * rate), dtype="<i2")
    spoken = {}
    with tempfile.TemporaryDirectory() as td:
        for offset, text in cues:
            if text not in spoken:
                aiff = Path(td) / f"cue{len(spoken)}.aiff"
                wav = aiff.with_suffix(".wav")
                sh("say", "-v", "Samantha", "-o", str(aiff), text, timeout=300)
                sh("afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav))
                with wave.open(str(wav)) as r:
                    spoken[text] = np.frombuffer(r.readframes(r.getnframes()), dtype="<i2")
            clip = spoken[text]
            i = int(offset * rate)
            j = min(i + len(clip), len(track))
            if j > i:
                track[i:j] = clip[: j - i]
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(track.tobytes())
    return out


def mux_audio_into_video(video, wav, name):
    """A copy of `video` carrying `wav` as its audio track (AAC in mp4), cached in MEDIA_DIR."""
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    out = MEDIA_DIR / name
    if out.exists():
        return out
    if shutil.which("afconvert") is None or shutil.which("swift") is None:
        pytest.skip("macOS afconvert/swift are not available on this platform (the muxed clip is not cached here)")
    m4a = out.with_suffix(".m4a")
    try:
        sh("afconvert", "-f", "m4af", "-d", "aac", str(wav), str(m4a), timeout=600)
        sh("swift", str(MUX_SWIFT), str(video), str(m4a), str(out), timeout=900)
    finally:
        m4a.unlink(missing_ok=True)
    return out


def make_speech_video_fixture(name="speech_video_8s.mp4"):
    """The 8 s red-ball clip, with "pineapple lighthouse" spoken over it.

    Ground truth: the picture says FEIWA, the soundtrack says pineapple lighthouse. Answering
    "what is said in this video?" with the spoken words is only possible if the audio arrived.
    """
    video = make_video_fixture(8)
    wav = make_speech_timeline_wav(8, [(0.6, SPEECH_VIDEO_SENTENCE)], "speech_video_8s.wav")
    return mux_audio_into_video(video, wav, name)


def make_long_speech_video_fixture(seconds=300, name="speech_video_300s.mp4"):
    """A 5-minute talking clip: filler every 20 s, `pineapple` at 0:08 and `walrus` at 4:10.

    Past OMNI_VIDEO_MAX_SECONDS (120 s) the adapter cuts this into 120/120/60 s segments, and
    4:10 falls in the third. A stitched answer that names `walrus` proves that segment carried
    its own slice of the soundtrack.
    """
    video = make_video_fixture(seconds, name=f"red_ball_{seconds}s.mp4")
    cues = [(t, FILLER_SENTENCE) for t in range(20, int(seconds) - 5, 20)]
    cues += [(8, EARLY_CUE_SENTENCE), (250, LATE_CUE_SENTENCE)]
    wav = make_speech_timeline_wav(seconds, cues, f"speech_timeline_{seconds}s.wav")
    return mux_audio_into_video(video, wav, name)


# ---------------------------------------------------------------- skip / fail markers


def skip_unless_box(n, port):
    host = f"box{n}"
    if not reachable(host, port):
        pytest.skip(
            f"{host}:{port} unreachable — Session {n} not complete "
            f"(see the design review). Re-run once box{n} is up."
        )


def url_host_port(url, port=None):
    """(host, port) a URL points at; `port` overrides the URL's own port (e.g. the
    WebUI on the gateway's host). Defaults: http 80, https 443."""
    parts = urllib.parse.urlsplit(url)
    if port is None:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    return parts.hostname, port


def skip_unless_url(url, what, port=None):
    """Skip unless the host:port behind `url` (from the *_URL config) accepts TCP.
    Never connects anywhere the URL config does not name, so an off-fleet run with
    GATEWAY_URL / PRIMARY_URL overridden never dials box1/box2 by name."""
    host, port = url_host_port(url, port)
    if not reachable(host, port):
        pytest.skip(
            f"{what} at {host}:{port} unreachable (from {url}) — that box's session not "
            f"complete (see the design review). Re-run once it is up."
        )


def skip_unless_gateway():
    """Gateway tests need GATEWAY_URL (default box2:4000) to answer *and* a key —
    LiteLLM 401s without one."""
    skip_unless_url(GATEWAY_URL, "gateway")
    if not gateway_key():
        host, port = url_host_port(GATEWAY_URL)
        pytest.skip(
            f"{host}:{port} reachable but no LITELLM_MASTER_KEY — write ~/AI/box3/gateway.env"
        )


def require_omni():
    if not service_up(f"{OMNI_URL}/health"):
        pytest.fail(
            f"omni adapter not answering at {OMNI_URL} — start it first "
            "(box3/scripts/run_omni.sh)"
        )


def require_engine():
    if not service_up(f"{ENGINE_URL}/health"):
        pytest.fail(
            f"mlx_vlm.server not answering at {ENGINE_URL} — start it first "
            "(box3/scripts/run_omni.sh)"
        )



HARNESS_RULE = (
    "HARNESS RULE: the harness never "
    "loads the replica (:8003/:8004) while omni media runs, and never runs omni media while the replica "
    "is resident. memguard SIGKILLed the replica engine twice (wired 48.9 GB: a "
    "cold replica load beside the loaded omni; wired 38.8 GB, reclaim 4.9 < 5.0 GB floor: a 30 s omni "
    "video prefill with the replica resident)."
)


def replica_engine_resident():
    """True when the replica's weights are loaded (:8003/health `engine_loaded`).

    False when the replica adapter does not answer: a replica that is not serving holds no weights
    through this adapter. Reads /health only, which never loads anything."""
    try:
        return bool(http_json(f"{REPLICA_URL}/health", timeout=10).get("engine_loaded"))
    except Exception:  # noqa: BLE001 - down / unreachable / not JSON = not resident
        return False


def omni_media_in_flight():
    """True while the omni adapter (:8001/health) has a request in flight or queued, or an async
    /v1/jobs job queued or running. False when the adapter does not answer."""
    try:
        h = http_json(f"{OMNI_URL}/health", timeout=10)
    except Exception:  # noqa: BLE001
        return False
    jobs = h.get("jobs") or {}
    return any(int(v or 0) > 0 for v in (h.get("inflight"), h.get("queued"),
                                         jobs.get("queued"), jobs.get("running")))


def require_replica_cold(reason):
    """Gate for rows that send media to the live omni: fail unless the replica is cold."""
    if replica_engine_resident():
        pytest.fail(
            f"{reason}: the replica engine is RESIDENT ({REPLICA_URL}/health engine_loaded=true). "
            f"{HARNESS_RULE} The replica is WARM (no idle unload): POST "
            f"{REPLICA_ENGINE_URL}/unload (its next request reloads it) and rerun; never run omni media beside it."
        )


def require_omni_idle(reason):
    """Gate for rows that load the replica: fail while omni has work in flight."""
    if omni_media_in_flight():
        pytest.fail(
            f"{reason}: omni is BUSY ({OMNI_URL}/health inflight/queued/jobs > 0). "
            f"{HARNESS_RULE} Rerun once omni is idle; never load the replica beside omni media."
        )


@pytest.fixture(scope="module")
def replica_must_be_cold(request):
    """Once per module: the harness rule's omni-side gate. Fully-live media modules apply it to
    every row (`pytestmark = pytest.mark.usefixtures("replica_must_be_cold")`); mixed modules apply
    it to their live rows only, so the in-process rows with a fake engine never depend on it."""
    require_replica_cold(f"{request.module.__name__} sends media to the live omni")


@pytest.fixture(scope="session")
def omni():
    require_omni()
    return OMNI_URL


@pytest.fixture(scope="session")
def engine():
    require_engine()
    return ENGINE_URL


@pytest.fixture(scope="session")
def audio_wav():
    return make_audio_fixture()


@pytest.fixture(scope="session")
def image_png():
    return make_image_fixture()


@pytest.fixture(scope="session")
def video_mp4():
    return make_video_fixture()

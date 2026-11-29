"""One-line request log on the generation adapter (box4/adapter/main.py, "request log").

Every POST /v1/images/generations and POST /v1/videos writes ONE line through the adapter's _log
(adapter.log) when it answers - success, an HTTPException, pydantic's 422 or any other error - and
an async /v1/videos job one more line when it ends. Fixed order, key=value, no prompt text:

  <ts> request req=<image|video-blocking|video-async-submit|video-async-done> lane=<model>
       size=<WxH|WxHx<n>f|-> seed=<n|-> seed_out=<n|-> ref=<yes|no> ref_strength=<v|->
       loras=<a,b|-> extra=<a,b|-> prompt_len=<n|-> prompt_sha=<8 hex|-> secs=<s.s>
       outcome=<ok|http<status>|error:<ExceptionClass>>

Valve ADAPTER_REQUEST_LOG on (default) | off, refused at import otherwise; GET /v1/models echoes it
as the top-level key `request_log`. `extra` lists the body keys the request model does not declare
as plain sorted names (the models keep pydantic's extra='ignore' - those keys are still ignored);
a `persons` key sent by a caller is one of them.

Rows (no GPU, no render: the adapter runs in-process under its own interpreter behind the fake
ComfyUI of tests/adapter_probe.py, which answers /prompt itself and never reaches a real ComfyUI):
  L1  a 4xx (unknown model 404, bad n 400, pydantic seed 422, unknown video model 404 on
      /v1/videos) -> exactly one line, outcome=http4xx, the fixed key order, req as stated
  L2  `extra` lists undeclared keys as plain sorted names; declared keys are never listed
  L3  the prompt text never appears in any log line; prompt_len / prompt_sha are its length and
      the first 8 hex of its sha256
  L4  a fake-ComfyUI success on an image lane, a reference on `image`, a blocking clip and an
      async clip: outcome=ok, size / seed / seed_out / ref / ref_strength / loras filled; the async
      clip writes the submit line and then exactly one video-async-done line
  L5  ADAPTER_REQUEST_LOG=off -> no request line at all (4xx and success); /v1/models says off
  L6  a bogus valve value refuses to start, naming the valve
  L7  graphs and responses with the valve on (the default) and off are identical on every kept id,
      through the app
Invented prompt only.
"""
import hashlib
import json
import re
import time

import pytest

from adapter_probe import ProbeWorker
from conftest import COMFY_PYTHON
from test_27_loras import (ADAPTER_DIR, GEN, KEPT_IDS, SUPPLIED_PNG, VIDEOS, _Probe, _b64,
                           loras_dir, probe_root)

# Item / job fields that differ between two equivalent runs (ids, stamps) - stripped before
# comparing the valve-on and valve-off bodies (L7).
VOLATILE = {"created", "id", "created_at", "completed_at", "queue_wait_seconds", "render_seconds"}
FIELDS = ("req", "lane", "size", "seed", "seed_out", "ref", "ref_strength", "loras", "extra",
          "prompt_len", "prompt_sha", "secs", "outcome")
LINE_RE = re.compile(
    r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d request "
    r"req=(?P<req>image|video-blocking|video-async-submit|video-async-done) "
    r"lane=(?P<lane>\S+) size=(?P<size>\S+) seed=(?P<seed>\S+) seed_out=(?P<seed_out>\S+) "
    r"ref=(?P<ref>yes|no) ref_strength=(?P<ref_strength>\S+) loras=(?P<loras>\S+) "
    r"extra=(?P<extra>\S+) prompt_len=(?P<prompt_len>\d+|-) prompt_sha=(?P<prompt_sha>[0-9a-f]{8}|-) "
    r"secs=(?P<secs>\d+\.\d) outcome=(?P<outcome>ok|http\d{3}|error:\w+)$")
MARKER = "ZQX-reqlog-marker-7731"
PROMPT = f"adult woman, 41 years old, reading in a quiet library, {MARKER}"
PROMPT_SHA = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]
UPLOAD_RE = re.compile(r"feiwa-ref/[A-Za-z0-9_.-]+")


def _start(root, loras_dir, env=None):
    (root / "input").mkdir(parents=True, exist_ok=True)
    (root / "temp").mkdir(parents=True, exist_ok=True)
    return ProbeWorker(COMFY_PYTHON, ADAPTER_DIR, fake_comfy=True,
                       env={"COMFY_INPUT_DIR": str(root / "input"),
                            "COMFY_TEMP_DIR": str(root / "temp"),
                            "LORAS_DIR": str(loras_dir),
                            "VIDEO_UNLOAD_AFTER_CLIP": "1", **(env or {})})


@pytest.fixture(scope="module")
def on(probe_root, loras_dir):
    root = probe_root / "reqlog-on"
    p = _Probe(_start(root, loras_dir), root, loras_dir)
    p.w.call("_lora_warm")
    yield p
    p.w.close()


@pytest.fixture(scope="module")
def off(probe_root, loras_dir):
    root = probe_root / "reqlog-off"
    p = _Probe(_start(root, loras_dir, {"ADAPTER_REQUEST_LOG": "off"}), root, loras_dir)
    p.w.call("_lora_warm")
    yield p
    p.w.close()


def _reset(p):
    p.reset()
    p.w.request("set", values={"GENERATION_TIMEOUT_S": 600, "VIDEO_TIMEOUT_S": 600})


def _await_job(p, job_id, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, job, _ = p.w.http("GET", f"{VIDEOS}/{job_id}")
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.2)
    pytest.fail(f"job {job_id} did not finish")


def _post(p, path, payload, wait_job=True):
    """(status, body, every log line, the request lines parsed)."""
    _reset(p)
    status, body, _ = p.w.http("POST", path, payload)
    if path == VIDEOS and status == 202 and wait_job:
        _await_job(p, body["id"])
        time.sleep(0.3)                          # the done line is written by the job's thread
    lines = p.w.request("log")["lines"]
    return status, body, lines, _request_lines(lines)


def _request_lines(lines):
    out = []
    for line in lines:
        if " request req=" in line:
            m = LINE_RE.match(line)
            assert m, f"request line does not parse: {line}"
            out.append(m.groupdict())
    return out


def _keys_in_order(line_dict):
    return list(line_dict) == list(FIELDS)


# ---------------------------------------------------------------- L1 + L2 + L3: 4xx rows

FOURXX = [
    # (id, path, payload, status, req)
    ("unknown-model", GEN, {"model": "image-nope", "prompt": PROMPT, "seed": 5,
                            "persons": 2, "user": "x"}, 404, "image"),
    ("bad-n-image", GEN, {"model": "image-sdxl-fast", "prompt": PROMPT, "n": 9, "persons": 2},
     400, "image"),
    ("bad-n-video", GEN, {"model": "video", "prompt": PROMPT, "n": 2, "persons": 2}, 400,
     "video-blocking"),
    ("pydantic-seed", GEN, {"model": "image-logo", "prompt": PROMPT, "seed": -3, "persons": 2},
     422, "image"),
    ("unknown-video-model", VIDEOS, {"model": "image-sdxl-fast", "prompt": PROMPT, "persons": 2},
     404, "video-async-submit"),
    ("pydantic-video-seed", VIDEOS, {"model": "video", "prompt": PROMPT, "seed": -1,
                                     "persons": 2}, 422, "video-async-submit"),
]


@pytest.mark.parametrize("case,path,payload,status,req", FOURXX, ids=[c[0] for c in FOURXX])
def test_l1_4xx_writes_exactly_one_line(on, case, path, payload, status, req):
    got, body, lines, reqs = _post(on, path, payload)
    assert got == status, f"{case}: {got} {body}"
    assert len(reqs) == 1, f"{case}: {len(reqs)} request lines: {lines}"
    (r,) = reqs
    assert _keys_in_order(r)
    assert r["outcome"] == f"http{status}"
    assert r["req"] == req
    assert r["lane"] == payload["model"]
    assert r["seed_out"] == "-"
    assert r["ref"] == "no" and r["ref_strength"] == "-" and r["loras"] == "-"
    # L2: the undeclared keys as plain sorted names; declared keys never listed
    extra = r["extra"].split(",")
    assert "persons" in extra, r["extra"]
    assert not {"model", "prompt", "seed", "n"} & set(extra)
    if "user" in payload:
        assert "user" in extra
    # L3: never the prompt
    assert r["prompt_len"] == str(len(PROMPT)) and r["prompt_sha"] == PROMPT_SHA
    assert not any(MARKER in line for line in lines), "the prompt text reached the log"
    assert not any(MARKER.lower() in line.lower() for line in lines)


def test_l1_a_4xx_after_validation_leaves_the_unresolved_fields_as_dash(on):
    """The loras check answers before the shape is parsed, so a loras 422 leaves the size '-';
    a bad shape never resolves either. The loras names are echoed from the raw body either way."""
    _, _, _, reqs = _post(on, GEN, {"model": "image-sdxl-fast", "prompt": PROMPT,
                                    "size": "1024x1024",
                                    "loras": [{"name": "NoSuchLora", "strength": 0.5}]})
    (r,) = reqs
    assert r["outcome"].startswith("http4") and r["loras"] == "NoSuchLora" and r["size"] == "-", r
    _, _, _, reqs = _post(on, GEN, {"model": "image-sdxl-fast", "prompt": PROMPT, "size": "7x7"})
    (r,) = reqs
    assert r["outcome"].startswith("http4") and r["size"] == "-", r


def test_l2_undeclared_keys_are_plain_sorted_names(on):
    _, _, _, reqs = _post(on, GEN, {"model": "image-nope", "prompt": PROMPT})
    assert reqs[0]["extra"] == "-"
    _, _, _, reqs = _post(on, GEN, {"model": "image-nope", "prompt": PROMPT, "persons": "3",
                                    "zeta": 1, "alpha": {"nested": "x"}})
    assert reqs[0]["extra"] == "alpha,persons,zeta"


# ---------------------------------------------------------------- L4: successes (fake ComfyUI)

def test_l4_image_ok_line(on):
    status, body, lines, reqs = _post(on, GEN, {"model": "image-sdxl-fast", "prompt": PROMPT,
                                                "seed": 4242, "size": "832x1216", "persons": 1,
                                                "loras": [{"name": "StyleA_SDXL", "strength": 0.8}]})
    assert status == 200, body
    (r,) = reqs
    assert r["req"] == "image" and r["outcome"] == "ok"
    assert r["size"] == "832x1216" and r["seed"] == "4242" and r["seed_out"] == "4242"
    assert r["extra"] == "persons"
    assert r["loras"] == "StyleA_SDXL"
    assert not any(MARKER in line for line in lines)


def test_l4_reference_ok_line(on):
    status, body, _, reqs = _post(on, GEN, {"model": "image", "prompt": PROMPT, "seed": 7,
                                            "size": "1024x1024",
                                            "reference_image": _b64(SUPPLIED_PNG),
                                            "reference_strength": 0.4})
    assert status == 200, body
    (r,) = reqs
    assert r["ref"] == "yes" and r["ref_strength"] == "0.4" and r["size"] == "1024x1024"
    assert r["outcome"] == "ok" and r["seed_out"] == "7"


def test_l4_blocking_clip_ok_line(on):
    status, body, _, reqs = _post(on, GEN, {"model": "video", "prompt": PROMPT, "seed": 11})
    assert status == 200, str(body)[:300]
    (r,) = reqs
    assert r["req"] == "video-blocking" and r["outcome"] == "ok"
    assert re.fullmatch(r"\d+x\d+x\d+f", r["size"]) and r["seed_out"] == "11"


@pytest.mark.parametrize("model", ["video"])
def test_l4_async_clip_submit_and_done(on, model):
    status, body, lines, reqs = _post(on, VIDEOS, {"model": model, "prompt": PROMPT, "seed": 21,
                                                   "persons": 2})
    assert status == 202, body
    # the fake ComfyUI finishes at once, so the job's thread may write its line first
    assert sorted(r["req"] for r in reqs) == ["video-async-done", "video-async-submit"], lines
    done, sub = sorted(reqs, key=lambda r: r["req"])
    assert sub["outcome"] == "ok" and done["outcome"] == "ok"
    for r in reqs:
        assert r["lane"] == model and r["seed"] == "21" and r["seed_out"] == "21"
        assert r["extra"] == "persons" and re.fullmatch(r"\d+x\d+x\d+f", r["size"])


def test_l4_async_clip_failure_done_line(on):
    _reset(on)
    on.w.request("fake", values={"fail": ["video"]})
    status, body, _ = on.w.http("POST", VIDEOS, {"model": "video", "prompt": PROMPT, "seed": 3})
    assert status == 202
    job = _await_job(on, body["id"])
    assert job["status"] == "failed"
    time.sleep(0.3)
    reqs = _request_lines(on.w.request("log")["lines"])
    on.w.request("fake", values={"fail": []})
    assert sorted(r["req"] for r in reqs) == ["video-async-done", "video-async-submit"]
    assert {r["req"]: r["outcome"] for r in reqs} == {"video-async-submit": "ok",
                                                       "video-async-done": "http502"}


# ---------------------------------------------------------------- L5: valve off

def test_l5_off_writes_no_line(off):
    for path, payload in [(GEN, {"model": "image-nope", "prompt": PROMPT, "persons": 2}),
                          (GEN, {"model": "image-sdxl-fast", "prompt": PROMPT, "seed": -1}),
                          (GEN, {"model": "image-sdxl-fast", "prompt": PROMPT, "seed": 5}),
                          (VIDEOS, {"model": "video", "prompt": PROMPT, "seed": 5})]:
        status, _, lines, reqs = _post(off, path, payload)
        assert status in (200, 202, 404, 422)
        assert reqs == [] and not any(" request " in line for line in lines), lines


def test_l5_models_echo(on, off):
    assert on.w.http("GET", "/v1/models")[1]["request_log"] == "on"
    assert off.w.http("GET", "/v1/models")[1]["request_log"] == "off"


# ---------------------------------------------------------------- L6: bogus valve

@pytest.mark.parametrize("bad", ["yes", "1", "ON"])
def test_l6_bogus_valve_refuses_to_start(probe_root, loras_dir, bad):
    with pytest.raises(RuntimeError) as err:
        _start(probe_root / f"bad-reqlog-{bad}", loras_dir, {"ADAPTER_REQUEST_LOG": bad})
    assert "ADAPTER_REQUEST_LOG" in str(err.value) and repr(bad) in str(err.value)


# ---------------------------------------------------------------- L7: graphs and responses unchanged by the valve

def _l7_cases():
    cases = []
    for model in KEPT_IDS:
        payload = {"model": model, "prompt": PROMPT, "seed": 1234, "persons": 2}
        if model == "image":
            cases.append((f"{model}-ref", GEN, dict(payload, reference_image=_b64(SUPPLIED_PNG),
                                                    reference_strength=0.3)))
        if model == "image-sdxl-fast":
            cases.append((f"{model}-loras", GEN,
                          dict(payload, loras=[{"name": "StyleA_SDXL", "strength": 0.5}])))
        cases.append((model, GEN, payload))
    cases.append(("video-async", VIDEOS, {"model": "video", "prompt": PROMPT, "seed": 99}))
    cases.append(("unknown", GEN, {"model": "image-nope", "prompt": PROMPT}))
    cases.append(("bad-seed", GEN, {"model": "image-sdxl-fast", "prompt": PROMPT, "seed": -1}))
    return cases


def _strip(obj):
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _graphs(p):
    return [(s["kind"], UPLOAD_RE.sub("feiwa-ref/X", json.dumps(s["graph"])))
            for s in p.subs()]


def test_l7_valve_on_and_off_agree(on, off):
    for case, path, payload in _l7_cases():
        results = []
        for p in (on, off):
            status, body, _, _ = _post(p, path, payload)
            results.append((status, json.dumps(_strip(body), sort_keys=True), _graphs(p)))
        assert results[1] == results[0], f"{case}: the valve changes the answer"
        assert results[0][2] or results[0][0] >= 400, f"{case}: nothing submitted"
    bodies = [p.w.http("GET", "/v1/models")[1] for p in (on, off)]
    assert json.dumps(bodies[0]["data"], sort_keys=True) == json.dumps(
        bodies[1]["data"], sort_keys=True), "the /v1/models rows differ"

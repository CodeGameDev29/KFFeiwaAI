"""Drive box4/adapter/main.py in-process, with no server, no port and no GPU.

The suite runs under the system Python, which has pytest but not fastapi; the adapter's own
interpreter (ComfyUI's venv) has fastapi but not pytest. So this file is both halves:

  ProbeWorker  - imported by the tests: starts `<COMFY_PYTHON> adapter_probe.py ...` and talks
                 to it in JSON lines over stdin/stdout.
  serve()      - the worker: imports the adapter's `main`, wraps `main.app` in FastAPI's
                 TestClient, and answers {"op": ...} lines until stdin closes.

With --fake-comfy the adapter's ComfyUI transport (_comfy, _comfy_raw, _comfy_post_no_body,
_upload_reference) is replaced by FakeComfy, which records every graph submitted, every /free
and every upload, writes the files ComfyUI would write (an uploaded reference, a
PreviewImage's temp file) and answers /history as ComfyUI 0.34 does - so the whole
video pipeline runs end to end in a second. Without it COMFY_URL points at a port
nothing listens on, so any request that reaches ComfyUI is a visible 503, never a real job.

The adapter prints its log lines to stdout; the worker moves them to a buffer (op "log") so
they cannot corrupt the protocol.
"""
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# A port nothing listens on: connection refused at once, so a stray ComfyUI call is a 503.
DEAD_COMFY_URL = "http://127.0.0.1:9"
GIB = 1024 ** 3


# ---------------------------------------------------------------- client half (pytest)

class ProbeWorker:
    """One adapter-in-a-subprocess. `request()` sends one op and returns its answer."""

    def __init__(self, python, adapter_dir, *, fake_comfy=False, workflows_dir=None, env=None,
                 cwd=None):
        cmd = [str(python), str(Path(__file__).resolve()), "--adapter-dir", str(adapter_dir)]
        if fake_comfy:
            cmd.append("--fake-comfy")
        if workflows_dir:
            cmd += ["--workflows-dir", str(workflows_dir)]
        full_env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                        COMFY_URL=DEAD_COMFY_URL)
        full_env.update(env or {})
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, cwd=cwd or adapter_dir,
                                     env=full_env)
        self._lock = threading.Lock()
        hello = self._read()
        if not hello.get("ready"):
            raise RuntimeError(f"probe worker did not start: {hello}")

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read().decode("utf-8", "replace")[-4000:]
            raise RuntimeError(f"probe worker exited ({self.proc.poll()}): {err}")
        return json.loads(line.decode("utf-8"))

    def request(self, op, **fields):
        with self._lock:
            self.proc.stdin.write((json.dumps({"op": op, **fields}) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
            ans = self._read()
        if "worker_error" in ans:
            raise RuntimeError(f"probe op {op} failed in the worker: {ans['worker_error']}")
        return ans

    def http(self, method, path, body=None):
        """(status, parsed JSON body or None, answer) - the answer also carries body_b64 and
        content_type for a non-JSON response (the MP4 content route)."""
        ans = self.request("http", method=method, path=path, json=body)
        return ans["status"], ans.get("json"), ans

    def call(self, fn, *args, **kwargs):
        """main.<fn>(*args, **kwargs). An HTTPException comes back as {"http_error": {...}}."""
        return self.request("call", fn=fn, args=list(args), kwargs=kwargs)["result"]

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()


# ---------------------------------------------------------------- worker half (adapter venv)

def _graph_kind(graph):
    classes = {n.get("class_type") for n in graph.values()}
    if "WanImageToVideo" in classes:
        return "clip"
    if "Wan22ImageToVideoLatent" in classes:
        return "video"
    if "PreviewImage" in classes:
        return "still"
    return "image"


class FakeComfy:
    """Just enough of ComfyUI 0.34's HTTP API for the adapter's render paths."""

    def __init__(self, main):
        self.main = main
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        with self.lock:
            self.counter = 0
            self.history, self.pending = {}, []
            self.submissions, self.events = [], []
            self.fail, self.hang, self.reject = set(), set(), set()
            self.vram_used = 20.0                   # GB; drops to 0.6 when a /free lands
            self.running_graph = None               # what /queue reports as running

    # -------------------------------------------------- transport replacements

    def comfy(self, path, payload=None, timeout=30):
        with self.lock:
            if path == "/prompt":
                return self._prompt(payload["prompt"])
            if path.startswith("/history/"):
                pid = path.rsplit("/", 1)[1]
                return {pid: self.history[pid]} if pid in self.history else {}
            if path == "/queue":
                running = [[0, "running-pid", self.running_graph, {}, []]] if self.running_graph else []
                running += [[0, pid, g, {}, []] for pid, g in self.pending]
                return {"queue_running": running, "queue_pending": []}
            if path == "/system_stats":
                return {"system": {"ram_free": 20 * GIB},
                        "devices": [{"type": "cuda", "vram_total": 24 * GIB,
                                     "vram_free": int((24 - self.vram_used) * GIB)}]}
        raise OSError(f"FakeComfy: no route {path}")

    def _prompt(self, graph):
        import urllib.error
        kind = _graph_kind(graph)
        if kind in self.reject:
            raise urllib.error.HTTPError(f"{self.main.COMFY_URL}/prompt", 400, "Bad Request", {},
                                         io.BytesIO(b'{"error": "fake rejection"}'))
        self.counter += 1
        pid = f"fake-{kind}-{self.counter:04d}"
        record = {"pid": pid, "kind": kind, "graph": graph}
        loads = [n["inputs"]["image"] for n in graph.values() if n.get("class_type") == "LoadImage"]
        if loads:                               # what LoadImage would find on disk right now
            path = self.main.COMFY_INPUT_DIR / loads[0]
            record["load_image"] = loads[0]
            record["load_image_present"] = path.exists()
            record["load_image_sha256"] = (hashlib.sha256(path.read_bytes()).hexdigest()
                                           if path.exists() else None)
        self.submissions.append(record)
        self.events.append(["submit", kind, pid])
        if kind in self.hang:
            self.pending.append((pid, graph))
            return {"prompt_id": pid}
        now = int(time.time() * 1000)
        status = {"status_str": "success", "completed": True,
                  "messages": [["execution_start", {"timestamp": now}],
                               ["execution_success", {"timestamp": now + 1500}]]}
        outputs = {}
        if kind in self.fail:
            status = {"status_str": "error", "completed": False,
                      "messages": [["execution_start", {"timestamp": now}],
                                   ["execution_error", {"exception_message": "fake failure"}]]}
        elif kind == "still":
            nid = next(k for k, n in graph.items() if n.get("class_type") == "PreviewImage")
            name = f"ComfyUI_temp_{self.counter:05d}_00001_.png"
            self.main.COMFY_TEMP_DIR.mkdir(parents=True, exist_ok=True)
            (self.main.COMFY_TEMP_DIR / name).write_bytes(self._still_bytes(pid))
            outputs[nid] = {"images": [{"filename": name, "subfolder": "", "type": "temp"}]}
        elif kind in ("clip", "video"):
            nid = next(k for k, n in graph.items() if n.get("class_type") == "SaveVideo")
            outputs[nid] = {"images": [{"filename": f"{pid}_00001_.mp4", "subfolder": "",
                                        "type": "output"}], "animated": [True]}
        else:
            nid = next(k for k, n in graph.items() if n.get("class_type") == "SaveImage")
            outputs[nid] = {"images": [{"filename": f"{pid}_00001_.png", "subfolder": "",
                                        "type": "output"}]}
        self.history[pid] = {"status": status, "outputs": outputs,
                             "prompt": [self.counter, pid, graph, {}, []]}
        return {"prompt_id": pid}

    @staticmethod
    def _still_bytes(pid):
        return PNG_MAGIC + f"fake start frame {pid}".encode()

    def comfy_raw(self, path, timeout=30):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(path).query)
        name = q["filename"][0]
        with self.lock:
            self.events.append(["view", q.get("type", ["output"])[0], name])
        if name.endswith(".mp4"):
            return b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64 + name.encode()
        if name.startswith("ComfyUI_temp_"):
            return (self.main.COMFY_TEMP_DIR / name).read_bytes()
        return PNG_MAGIC + name.encode()

    def comfy_post_no_body(self, path, payload, timeout=20):
        with self.lock:
            self.events.append(["post", path, payload])
            if path == "/free" and payload.get("unload_models"):
                self.vram_used = 0.6
            elif path == "/queue":                  # the 504 path dequeues what it walked away from
                drop = set(payload.get("delete") or [])
                self.pending = [(p, g) for p, g in self.pending if p not in drop]
            elif path == "/interrupt":
                self.pending = [(p, g) for p, g in self.pending if p != payload.get("prompt_id")]
        return 200

    def upload_reference(self, raw, name):
        folder = self.main.COMFY_INPUT_DIR / self.main.REF_SUBFOLDER
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(raw)
        with self.lock:
            self.events.append(["upload", f"{self.main.REF_SUBFOLDER}/{name}",
                                hashlib.sha256(raw).hexdigest()])
        return f"{self.main.REF_SUBFOLDER}/{name}"

    def state(self):
        with self.lock:
            return {"submissions": self.submissions, "events": self.events}


class _LogCapture:
    """sys.stdout for the adapter's print() log lines: kept, never written to the protocol."""

    def __init__(self):
        self.lines, self.lock, self.partial = [], threading.Lock(), ""

    def write(self, s):
        with self.lock:
            self.partial += s
            *done, self.partial = self.partial.split("\n")
            self.lines += done
        return len(s)

    def flush(self):
        pass


def _jsonable(v):
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (tuple, set)):
        return [_jsonable(x) for x in v]
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


def serve(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--fake-comfy", action="store_true")
    ap.add_argument("--workflows-dir")
    args = ap.parse_args(argv)

    proto = sys.stdout
    logs = _LogCapture()
    sys.stdout = logs
    sys.path.insert(0, args.adapter_dir)
    import warnings
    warnings.simplefilter("ignore")
    import main                                          # the adapter under test
    from fastapi import HTTPException
    from fastapi.testclient import TestClient
    if args.workflows_dir:
        main.WORKFLOWS_DIR = Path(args.workflows_dir)
    fake = None
    if args.fake_comfy:
        fake = FakeComfy(main)
        main._comfy, main._comfy_raw = fake.comfy, fake.comfy_raw
        main._comfy_post_no_body, main._upload_reference = fake.comfy_post_no_body, fake.upload_reference
    # No `with`: the lifespan (the reference sweep thread) must not run against a real folder.
    client = TestClient(main.app, raise_server_exceptions=False)

    def answer(obj):
        proto.write(json.dumps(_jsonable(obj)) + "\n")
        proto.flush()

    answer({"ready": True, "main": str(Path(main.__file__).resolve())})
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            op = msg["op"]
            if op == "http":
                r = client.request(msg["method"], msg["path"], json=msg.get("json"))
                out = {"status": r.status_code, "content_type": r.headers.get("content-type")}
                try:
                    out["json"] = r.json()
                except ValueError:
                    out["json"] = None
                    out["body_b64"] = base64.b64encode(r.content).decode()
                answer(out)
            elif op == "call":
                try:
                    res = getattr(main, msg["fn"])(*msg.get("args", []), **msg.get("kwargs", {}))
                except HTTPException as e:
                    res = {"http_error": {"status": e.status_code, "detail": e.detail}}
                answer({"result": res})
            elif op == "get":
                answer({"result": getattr(main, msg["name"])})
            elif op == "set":
                for k, v in msg["values"].items():
                    if k in ("COMFY_INPUT_DIR", "COMFY_TEMP_DIR", "WORKFLOWS_DIR", "LORAS_DIR"):
                        v = Path(v)
                    setattr(main, k, v)
                answer({"ok": True})
            elif op == "fake":
                for k, v in msg.get("values", {}).items():
                    setattr(fake, k, set(v) if k in ("fail", "hang", "reject") else v)
                answer({"ok": True})
            elif op == "fake_state":
                answer(fake.state())
            elif op == "fake_reset":
                fake.reset()
                answer({"ok": True})
            elif op == "log":
                with logs.lock:
                    lines = list(logs.lines)
                    if msg.get("clear"):
                        logs.lines.clear()
                answer({"lines": lines})
            elif op == "sleep":
                time.sleep(float(msg["seconds"]))
                answer({"ok": True})
            else:
                answer({"worker_error": f"unknown op {op!r}"})
        except Exception as e:                    # noqa: BLE001 - report, keep serving
            import traceback
            answer({"worker_error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc()[-3000:]})


if __name__ == "__main__":
    serve(sys.argv[1:])

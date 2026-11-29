#!/usr/bin/env python3
"""Box 1 decode-speed harness — one configuration per invocation.


Usage (Windows-side python 3, stdlib only — no new deps):

    python box1\\scripts\\measure_decode.py --label baseline --startup-seconds 0 \\
        --notes "no restart; instance up since ..."


Deliberate deviation from the fixed prompt, stated so it is not mistaken
for sloppiness: each request is prefixed with a unique run id. Prefix caching is ON
on this box, so a byte-identical prompt would make every run after the warmup a
cache hit and TTFT would measure the cache, not a prefill. The nonce is ~10 tokens
in front of the same fixed body, so the decode measurement is unchanged and TTFT is
an honest cold ~1,000-token prefill. Pass --no-nonce for the literal fixed prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MEASUREMENTS = os.path.join(REPO_ROOT, "box1", "measurements.json")
SERVING_ENV = os.path.join(REPO_ROOT, "box1", "serving.env")
RESULT_KEY = "decode_speed_2026-09-15"

# ~52 tokens of fixed, boring prose. Repeated to build the ~1,000-token prompt.
PARAGRAPH = (
    "The maintenance record notes that the primary pump assembly was inspected on a "
    "Tuesday, that the impeller clearance measured within tolerance, that the seal "
    "housing showed no weeping, and that the technician logged the vibration reading "
    "at the outboard bearing before returning the unit to service without further "
    "comment. "
)
PARAGRAPH_REPEATS = 17
QUESTION = (
    "\n\nRead the maintenance record above. Write a long, thorough, and detailed "
    "analysis of at least two thousand words covering inspection methodology, "
    "tolerance interpretation, seal-failure modes, vibration diagnostics, record "
    "keeping practice, and everything else you consider relevant. Do not summarise "
    "and do not stop early; keep writing in full paragraphs."
)


# --------------------------------------------------------------------------- HTTP


def _get_json(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def wait_for_ready(base_url: str, timeout_s: float = 900.0) -> dict:
    """Poll /health until 200, then read /v1/models. Returns model info."""
    deadline = time.time() + timeout_s
    t0 = time.time()
    last_err = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=5) as resp:
                if resp.status == 200:
                    break
        except Exception as exc:  # connection refused while loading
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    else:
        raise TimeoutError(f"/health never returned 200 within {timeout_s}s (last: {last_err})")
    health_s = time.time() - t0
    status, models = _get_json(base_url + "/v1/models")
    data = models.get("data", [])
    if not data:
        raise RuntimeError("/v1/models returned no models")
    m = data[0]
    return {
        "health_wait_s": round(health_s, 2),
        "model_id": m.get("id"),
        "max_model_len": m.get("max_model_len"),
        "root": m.get("root"),
        "models_status": status,
    }


def build_prompt(use_nonce: bool) -> str:
    body = PARAGRAPH * PARAGRAPH_REPEATS + QUESTION
    if not use_nonce:
        return body
    return f"[run {uuid.uuid4().hex[:12]}] " + body


def chat_stream(base_url: str, prompt: str, max_tokens: int, timeout_s: float = 900.0) -> dict:
    """One streamed completion. Returns timings and token counts (or an error)."""
    payload = {
        "model": "primary",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_send = time.perf_counter()
    t_first = None
    t_last = None
    deltas = 0
    usage = None
    finish_reason = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                blob = line[5:].strip()
                if blob == "[DONE]":
                    break
                try:
                    chunk = json.loads(blob)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    d = ch.get("delta") or {}
                    # vLLM 0.29 + --reasoning-parser qwen3 streams thinking tokens
                    # under delta.reasoning (NOT reasoning_content, which is the
                    # non-streaming field name); the opening role chunk carries
                    # content:"" and must not count as a token.
                    text = ((d.get("content") or "") + (d.get("reasoning") or "")
                            + (d.get("reasoning_content") or ""))
                    if text:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        deltas += 1
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    if t_first is None:
        return {"error": "no content deltas received", "usage": usage}

    completion_tokens = (usage or {}).get("completion_tokens") or deltas
    prompt_tokens = (usage or {}).get("prompt_tokens")
    decode_window = (t_last - t_first) if t_last and t_last > t_first else None
    tps = ((completion_tokens - 1) / decode_window) if decode_window else None
    return {
        "ttft_s": round(t_first - t_send, 3),
        "decode_window_s": round(decode_window, 3) if decode_window else None,
        "decode_tps": round(tps, 2) if tps else None,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "delta_chunks": deltas,
        "wall_s": round(time.perf_counter() - t_send, 3),
        "finish_reason": finish_reason,
        "usage_reported": usage is not None,
    }


# ---------------------------------------------------------------------- nvidia-smi


def smi_used_total():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip().splitlines()[0]
        used, total = (int(x.strip()) for x in out.split(","))
        return used, total
    except Exception:
        return None, None


class VramSampler(threading.Thread):
    """1 Hz nvidia-smi sampler; keeps the peak of memory.used."""

    def __init__(self):
        super().__init__(daemon=True)
        self._stop = threading.Event()
        self.peak = 0
        self.total = None
        self.samples = 0

    def run(self):
        while not self._stop.is_set():
            used, total = smi_used_total()
            if used is not None:
                self.samples += 1
                self.total = total
                if used > self.peak:
                    self.peak = used
            self._stop.wait(1.0)

    def stop(self):
        self._stop.set()
        self.join(timeout=5)


# ------------------------------------------------------------------- box evidence


def serving_env_values() -> dict:
    vals = {}
    try:
        with open(SERVING_ENV, "r", encoding="utf-8-sig") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip()
    except OSError as exc:
        vals["_error"] = str(exc)
    return vals


def run_capture(cmd, timeout=60) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "").strip() or (p.stderr or "").strip()
    except Exception as exc:
        return f"<{type(exc).__name__}: {exc}>"


def serving_env_diff() -> str:
    return run_capture(["git", "-C", REPO_ROOT, "diff", "--", "box1/serving.env"])


def vllm_cmdline() -> str:
    return run_capture(["wsl.exe", "-d", "Ubuntu", "-e", "pgrep", "-af", "vllm serve"])


def engine_log_lines() -> list:
    out = run_capture([
        "wsl.exe", "-d", "Ubuntu", "-e", "bash", "-c",
        "grep -nE 'GPU KV cache size|Maximum concurrency|Capturing CUDA graph|"
        "torch.compile takes|out of memory|OutOfMemoryError' ~/primary.log | tail -8",
    ])
    return [l for l in out.splitlines() if l.strip()]


# --------------------------------------------------------------------------- main


def median_of(vals):
    vals = [v for v in vals if v]
    return round(statistics.median(vals), 2) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Box 1 decode-speed measurement (measure only).")
    ap.add_argument("--label", required=True, help="configuration label for the record")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--startup-seconds", type=float, default=None,
                    help="measured /End -> /health 200, supplied by the caller")
    ap.add_argument("--notes", default="")
    ap.add_argument("--no-nonce", action="store_true", help="literal fixed prompt (prefix-cache hits)")
    ap.add_argument("--skip-c3", action="store_true")
    ap.add_argument("--no-write", action="store_true", help="print the record, do not append it")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    print(f"[{args.label}] waiting for /health ...", flush=True)
    info = wait_for_ready(base)
    print(f"[{args.label}] ready: {info}", flush=True)

    idle_used, total = smi_used_total()
    print(f"[{args.label}] idle VRAM {idle_used}/{total} MiB", flush=True)

    sampler = VramSampler()
    sampler.start()

    prompt_tokens_seen = []

    # warmup
    print(f"[{args.label}] warmup ...", flush=True)
    warm = chat_stream(base, build_prompt(not args.no_nonce), args.max_tokens)
    print(f"[{args.label}] warmup: {warm}", flush=True)

    singles = []
    for i in range(args.runs):
        r = chat_stream(base, build_prompt(not args.no_nonce), args.max_tokens)
        print(f"[{args.label}] single {i+1}/{args.runs}: {r}", flush=True)
        singles.append(r)
        if r.get("prompt_tokens"):
            prompt_tokens_seen.append(r["prompt_tokens"])

    c3 = []
    if not args.skip_c3:
        for i in range(args.runs):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [ex.submit(chat_stream, base, build_prompt(not args.no_nonce), args.max_tokens)
                        for _ in range(args.concurrency)]
                batch = [f.result() for f in futs]
            wall = time.perf_counter() - t0
            toks = sum(b.get("completion_tokens") or 0 for b in batch)
            agg = round(toks / wall, 2) if wall else None
            print(f"[{args.label}] c{args.concurrency} {i+1}/{args.runs}: wall={wall:.1f}s "
                  f"agg={agg} tok/s per-stream={[b.get('decode_tps') for b in batch]}", flush=True)
            c3.append({"wall_s": round(wall, 2), "aggregate_tok_s": agg,
                       "per_stream": batch})

    sampler.stop()
    peak = sampler.peak or None
    free_at_peak = (total - peak) if (peak and total) else None

    per_stream_all = [b.get("decode_tps") for run in c3 for b in run["per_stream"]]
    record = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "max_model_len": info["max_model_len"],
        "model_id": info["model_id"],
        "model_root": info["root"],
        "serving_env": {k: v for k, v in serving_env_values().items()
                        if k in ("MODEL_ARTIFACT", "QUANT_FLAGS", "KV_CACHE_DTYPE",
                                 "MAX_MODEL_LEN", "KV_CACHE_MEMORY_BYTES",
                                 "MAX_NUM_BATCHED_TOKENS", "MAX_NUM_SEQS",
                                 "GPU_MEM_UTIL", "FLASHINFER_WORKSPACE_BYTES")},
        "serving_env_diff_vs_committed": serving_env_diff(),
        "vllm_cmdline": vllm_cmdline(),
        "prompt_tokens": median_of(prompt_tokens_seen) or (prompt_tokens_seen[:1] or [None])[0],
        "max_tokens": args.max_tokens,
        "ttft_s": median_of([r.get("ttft_s") for r in singles]),
        "ttft_s_all": [r.get("ttft_s") for r in singles],
        "decode_tps_single_median": median_of([r.get("decode_tps") for r in singles]),
        "decode_tps_single_all": [r.get("decode_tps") for r in singles],
        "decode_tps_c3_per_stream_median": median_of(per_stream_all),
        "decode_tps_c3_aggregate_median": median_of([r.get("aggregate_tok_s") for r in c3]),
        "c3_runs": [{"wall_s": r["wall_s"], "aggregate_tok_s": r["aggregate_tok_s"],
                     "per_stream_tps": [b.get("decode_tps") for b in r["per_stream"]],
                     "per_stream_ttft_s": [b.get("ttft_s") for b in r["per_stream"]],
                     "errors": [b.get("error") for b in r["per_stream"] if b.get("error")]}
                    for r in c3],
        "single_runs": singles,
        "warmup": warm,
        "vram_used_mib_idle": idle_used,
        "vram_used_mib_peak": peak,
        "vram_total_mib": total,
        "vram_free_mib_at_peak": free_at_peak,
        "vram_samples": sampler.samples,
        "startup_seconds": args.startup_seconds,
        "engine_log_lines": engine_log_lines(),
        "notes": args.notes,
    }

    print(json.dumps({k: record[k] for k in (
        "label", "max_model_len", "ttft_s", "decode_tps_single_median",
        "decode_tps_c3_per_stream_median", "decode_tps_c3_aggregate_median",
        "vram_used_mib_idle", "vram_used_mib_peak", "vram_free_mib_at_peak",
        "startup_seconds")}, indent=2), flush=True)

    if args.no_write:
        return 0

    with open(MEASUREMENTS, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    bucket = data.get(RESULT_KEY)
    if not isinstance(bucket, list):
        bucket = []
    bucket.append(record)
    data[RESULT_KEY] = bucket
    # Same shape as conftest.record_measurement: indent 2, no trailing newline,
    # so this harness and the pytest tier leave byte-compatible files.
    tmp = MEASUREMENTS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, MEASUREMENTS)
    print(f"appended '{args.label}' to {RESULT_KEY} in {MEASUREMENTS} "
          f"({len(bucket)} record(s))", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

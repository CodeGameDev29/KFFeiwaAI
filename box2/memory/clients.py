"""The memory engine's two outbound clients, and the contention cap.


**Gateway (box2:4000) — every generation call, under a dedicated virtual key.**
Per the design review, vLLM has no priority scheduling, so read-time memory
generation is kept off interactive chat's throat from outside the engine. The key
is minted once with `max_parallel_requests=2` — Box 1 serves `MAX_NUM_SEQS=4`, so
a cap of 2 leaves at least half the sequence slots for chat — plus `rpm_limit=60`,
and is written to `box2/.env` as `MEMORY_GATEWAY_KEY`. It is never printed.

"""
from __future__ import annotations

import asyncio
import logging

import httpx

try:  # started as `uvicorn memory.main:app --app-dir box2` (run_memory.ps1)
    from memory.config import fingerprint, secret, write_env_value
except ImportError:  # started from inside box2/memory
    from config import fingerprint, secret, write_env_value

log = logging.getLogger("feiwa.memory.clients")


class GenerationBudgetExceeded(RuntimeError):
    pass


class QueryBudget:
    """Per-query generation-call budget — `MEMORY_MAX_GENERATION_CALLS` (15).

    The architecture calls a memory query "five to fifteen generation calls" and
    the platform's most call-intensive workload; an unbounded graph is how one
    query excludes interactive chat from Box 1 for minutes. The ceiling is
    enforced *here*, at the only place a generation call can be made, so no future
    node can route around it."""

    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0
        self.calls: list[dict] = []

    def take(self, node: str):
        if self.used >= self.limit:
            raise GenerationBudgetExceeded(
                f"generation call budget exhausted: {self.used}/{self.limit} "
                f"(services.env MEMORY_MAX_GENERATION_CALLS) at node {node!r}"
            )
        self.used += 1

    def record(self, node: str, model: str, took_s: float, usage: dict | None):
        self.calls.append(
            {
                "node": node,
                "model": model,
                "s": round(took_s, 3),
                "prompt_tokens": (usage or {}).get("prompt_tokens"),
                "completion_tokens": (usage or {}).get("completion_tokens"),
            }
        )

    def usage(self) -> dict:
        p = sum(c["prompt_tokens"] or 0 for c in self.calls)
        c = sum(c["completion_tokens"] or 0 for c in self.calls)
        return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}


class Encoders:
    def __init__(self, cfg, client: httpx.AsyncClient):
        self.cfg = cfg
        self.http = client

    async def health(self) -> dict | None:
        try:
            r = await self.http.get(f"{self.cfg.encoders_url}/health", timeout=10)
            return r.json()
        except (httpx.HTTPError, ValueError):
            return None

    async def embed(self, texts: list[str], input_type: str = "document") -> list[list[float]]:
        """`input_type` is load-bearing, not decoration: Qwen3-Embedding is
        asymmetric — a query carries the model card's instruction prefix and a
        document carries none. Ingest is `document`, retrieval is `query`."""
        r = await self.http.post(
            f"{self.cfg.encoders_url}/v1/embeddings",
            json={"input": texts, "input_type": input_type},
            timeout=self.cfg.encoders_timeout_s,
        )
        r.raise_for_status()
        return [row["embedding"] for row in r.json()["data"]]

    async def rerank(self, query: str, documents: list[str], top_n: int | None = None):
        payload = {"query": query, "documents": documents}
        if top_n:
            payload["top_n"] = top_n
        r = await self.http.post(
            f"{self.cfg.encoders_url}/v1/rerank",
            json=payload,
            timeout=self.cfg.encoders_timeout_s,
        )
        r.raise_for_status()
        return r.json()["results"]


class Gateway:
    """LiteLLM front door. Holds the dedicated virtual key and nothing else."""

    def __init__(self, cfg, client: httpx.AsyncClient):
        self.cfg = cfg
        self.http = client
        self.key: str | None = None
        self.key_source = "none"  # dedicated | minted | master | none
        self.slots = asyncio.Semaphore(max(1, int(cfg.key_max_parallel)))
        self.throttled = 0

    # ------------------------------------------------------------------ key

    async def ensure_key(self) -> str:
        """Return the dedicated key, minting it once if `box2/.env` has none.

        Falling back to the master key would work and would *silently* remove the
        parallel-request cap, so it is a loud degradation, not a quiet one: the
        health body says `key: "master"` and the log says why."""
        existing = secret("MEMORY_GATEWAY_KEY")
        if existing:
            self.key, self.key_source = existing, "dedicated"
            log.info("gateway key: MEMORY_GATEWAY_KEY from box2/.env (%s)",
                     fingerprint(existing))
            return existing

        master = secret("LITELLM_MASTER_KEY")
        if not master:
            log.error(
                "no MEMORY_GATEWAY_KEY and no LITELLM_MASTER_KEY — generation "
                "calls reach the gateway with no key. Run box2/scripts/generate_keys.ps1."
            )
            self.key, self.key_source = None, "none"
            return ""

        body = {
            "key_alias": self.cfg.key_alias,
            "user_id": self.cfg.key_alias,
            "max_parallel_requests": self.cfg.key_max_parallel,
            "rpm_limit": self.cfg.key_rpm,
            "metadata": {
                "service": "memory-engine",
                "port": self.cfg.port,
                "why": "the design review's contention cap",
            },
        }
        minted = await self._mint(master, body)
        if minted is None:
            # The alias exists but its value is not in box2/.env, and LiteLLM
            # never hands a key value back twice. The orphan is unusable by
            # anything (nothing else knows it), so retire it and mint again.
            log.warning(
                "virtual key alias %r already exists at the gateway but is not in "
                "box2/.env — deleting the orphan and minting a new one",
                self.cfg.key_alias,
            )
            await self.http.post(
                f"{self.cfg.gateway_url}/key/delete",
                json={"key_aliases": [self.cfg.key_alias]},
                headers={"Authorization": f"Bearer {master}"},
                timeout=30,
            )
            minted = await self._mint(master, body)

        if not minted:
            log.error(
                "could not mint the dedicated virtual key; falling back to the "
                "MASTER key — the parallel-request cap is NOT in force"
            )
            self.key, self.key_source = master, "master"
            return master

        action = write_env_value(
            "MEMORY_GATEWAY_KEY",
            minted,
            comment=(
                "Dedicated gateway virtual key for the memory engine (box2:8400).\n"
                f"Minted once by box2/memory/clients.py: alias/user_id "
                f"'{self.cfg.key_alias}', max_parallel_requests "
                f"{self.cfg.key_max_parallel}, rpm_limit {self.cfg.key_rpm}.\n"
                "The cap is the design review's contention guard: Box 1\n"
                "serves MAX_NUM_SEQS=4, so memory read-time generation may hold at\n"
                "most half the sequence slots. Chat keys are uncapped. Delete this\n"
                "line to have a fresh key minted at the next start."
            ),
        )
        log.info(
            "minted dedicated gateway key (%s), %s in box2/.env as "
            "MEMORY_GATEWAY_KEY; max_parallel_requests=%d rpm=%d",
            fingerprint(minted), action, self.cfg.key_max_parallel, self.cfg.key_rpm,
        )
        self.key, self.key_source = minted, "minted"
        return minted

    async def _mint(self, master: str, body: dict) -> str | None:
        try:
            r = await self.http.post(
                f"{self.cfg.gateway_url}/key/generate",
                json=body,
                headers={"Authorization": f"Bearer {master}"},
                timeout=60,
            )
        except httpx.HTTPError as exc:
            log.error("POST /key/generate failed: %s", exc)
            return ""
        if r.status_code == 200:
            return r.json().get("key") or ""
        text = r.text[:400]
        if "already exists" in text or r.status_code == 400:
            return None  # caller retires the orphan alias and retries
        log.error("POST /key/generate -> HTTP %s: %s", r.status_code, text)
        return ""

    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}

    def key_info(self) -> dict:
        return {
            "source": self.key_source,
            "alias": self.cfg.key_alias,
            "fingerprint": fingerprint(self.key) if self.key else None,
            "max_parallel_requests": self.cfg.key_max_parallel,
            "rpm_limit": self.cfg.key_rpm,
            "capped": self.key_source in ("dedicated", "minted"),
            "local_parallel_slots": int(self.cfg.key_max_parallel),
            "throttled_calls": self.throttled,
        }

    async def reachable(self) -> bool:
        try:
            r = await self.http.get(
                f"{self.cfg.gateway_url}/v1/models", headers=self.headers(), timeout=10
            )
            return r.status_code < 500
        except httpx.HTTPError:
            return False

    # --------------------------------------------------------------- chat

    async def chat(self, messages: list[dict], max_tokens: int, user: str,
                   node: str, budget: QueryBudget, model: str | None = None,
                   timeout: float | None = None, path: str = "kb",
                   extra: dict | None = None) -> dict:
        """One generation call, counted against the per-query budget.

        The request carries `user` (so the gateway's spend log attributes it) and
        `metadata.feiwa_path` (so a log line says which of the architecture's two
        paths issued it — `kb` for a read-time query, `memory-write` for the
        extraction and adjudication calls). Thinking is off — see the
        module docstring.

        """
        import time

        budget.take(node)
        payload = {
            "model": model or self.cfg.generation_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "user": user,
            "chat_template_kwargs": {"enable_thinking": False},
            "metadata": {
                "feiwa_path": path,
                "feiwa_node": node,
                "feiwa_user": user,
                "service": "memory-engine",
            },
        }
        payload.update(extra or {})
        t0 = time.time()
        async with self.slots:
            for attempt in range(3):
                r = await self.http.post(
                    f"{self.cfg.gateway_url}/v1/chat/completions",
                    json=payload,
                    headers=self.headers(),
                    timeout=timeout or self.cfg.request_timeout_s,
                )
                if r.status_code != 429:
                    break
                # Someone else is holding this key's parallel slots. The request
                # never reached Box 1, so this is a retry of the same call, not a
                # second generation call — the budget is not charged again.
                self.throttled += 1
                log.warning(
                    "gateway throttled the memory key at node %s (attempt %d/3); "
                    "waiting and retrying", node, attempt + 1,
                )
                await asyncio.sleep(2 + 3 * attempt)
        took = time.time() - t0
        r.raise_for_status()
        body = r.json()
        served = body.get("model") or (model or self.cfg.generation_model)
        budget.record(node, served, took, body.get("usage"))
        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {
            "content": (message.get("content") or "").strip(),
            "reasoning": message.get("reasoning_content"),
            "finish_reason": choice.get("finish_reason"),
            "model": served,
            "usage": body.get("usage") or {},
            "took_s": took,
        }

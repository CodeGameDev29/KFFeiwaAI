"""


**Read path and write path.** Everything above `observe` is the read path built
first. The write path — the extraction model on 8100 proposing facts from finished
conversations, `primary` adjudicating what collides, both behind a durable queue —
lives in `writer.py`, `extract.py`, `adjudicate.py` and
`turnqueue.py`. **It opens only when backup and restore are verified**
(`box2/tests/test_50_memory_write.py::test_backup_and_restore_verified` records
`backup_restore_verified` in `box2/measurements.json`; the platform design), and
this engine checks that itself at startup rather than trusting a config flag —
`/health`'s `write_path` block reports the state and the reason for it.

`POST /v1/memory/facts` is not the write path: it is the seeded-fact API the read
tests need, the endpoint a user's own correction goes through, and the final step
the extraction pipeline calls (through `facts.write_fact_core`, the same code)
once a proposal has been adjudicated.

**Network posture.** This engine binds all interfaces (0.0.0.0) and checks
no key: anything that can reach the port can call it, and the caller's
identity comes from the request, unchecked. Put auth in front of it before
the port is reachable from anywhere you do not trust.


"""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from typing import Any

import httpx
from fastapi import Body, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

try:  # started as `uvicorn memory.main:app --app-dir box2` (run_memory.ps1)
    from memory import store as store_mod
    from memory.chunking import Chunker
    from memory.clients import Encoders, Gateway
    from memory.config import MemoryConfig, measurement
    from memory.facts import close_orphan_utterances, write_fact_core
    from memory.graph import MemoryGraph, now_iso, parse_as_of
    from memory.recall import recall_core
    from memory.episodes import close_chat_episodes, recall_episodes_core
    from memory.retract import label_fingerprints, record_retraction, retract_core
    from memory.turnqueue import Backpressure
    from memory.writer import TUNABLE, WritePath
    from memory import panel as panel_mod
except ImportError:  # started from inside box2/memory
    import store as store_mod
    from chunking import Chunker
    from clients import Encoders, Gateway
    from config import MemoryConfig, measurement
    from facts import close_orphan_utterances, write_fact_core  # type: ignore[no-redef]
    from graph import MemoryGraph, now_iso, parse_as_of
    from recall import recall_core
    from episodes import close_chat_episodes, recall_episodes_core  # type: ignore[no-redef]
    from retract import (label_fingerprints, record_retraction,  # type: ignore[no-redef]
                         retract_core)
    from turnqueue import Backpressure
    from writer import TUNABLE, WritePath
    import panel as panel_mod  # type: ignore[no-redef]

log = logging.getLogger("feiwa.memory")

MODEL_NAME = "kb"
MODEL_ALIASES = {"kb", "memory", "memory-engine", "feiwa-kb", "knowledge-base"}
DOC_NAMESPACE = uuid.UUID("6f1c3a92-4b7d-5e21-9a44-0c2f7b19e8d3")

STARTED = time.time()


class Engine:
    """Process-wide state. One of everything; the collections are the only thing
    on this box that cannot be rebuilt from source, so nothing here creates,
    drops or rewrites them outside `ensure`."""

    def __init__(self):
        self.cfg = MemoryConfig.load()
        self.http: httpx.AsyncClient | None = None
        self.store: store_mod.Store | None = None
        self.encoders: Encoders | None = None
        self.gateway: Gateway | None = None
        self.chunker: Chunker | None = None
        self.graph: MemoryGraph | None = None
        self.write: WritePath | None = None
        self.collections_state: dict[str, str] = {}
        self.last_error: str | None = None
        self.migration: dict = {"ran": False}
        self.counters = {
            "queries": 0,
            "query_errors": 0,
            "generation_calls_total": 0,
            "generation_calls_last_query": None,
            "hops_total": 0,
            "ingest_documents": 0,
            "ingest_chunks": 0,
            "facts_written": 0,
            "facts_superseded": 0,
            "facts_retracted": 0,
            "health_probes": 0,
            "last_query_s": None,
            # recall. `recalls` counts turns that ASKED, `recall_misses`
            # the ones that were answered with nothing — the ratio is how a
            # future "memory never seems to be used" report gets diagnosed
            # without a repro.
            "recalls": 0,
            "recall_facts_total": 0,
            "recall_misses": 0,
            "last_recall_ms": None,
            "last_recall_mode": None,
            "retract_calls": 0,
            "retract_hits": 0,
            "retract_misses": 0,
            "retract_lexical": 0,
            "retract_semantic": 0,
            "utterances_closed_by_supersession": 0,
            "episode_recalls": 0,
            "episode_recall_misses": 0,
            "last_episode_recall_ms": None,
            "episodes_closed_everything": 0,
            "episodes_closed_chat_deleted": 0,
            # ...and the purge surface (`/v1/memory/test/purge_episodes`)
            "episode_purges": 0,
            # memory: a "forget the X,
            # <do something else>" that reached /v1/memory/retract (a filter
            # before 1.10.3, a direct call) and was answered as the editing
            # instruction it is - nothing closed
            "episodes_forget_editing_instructions_ignored": 0,
            # an OLD-qualified forget that closed nothing because the
            # current value already superseded an earlier one, or a lexical
            # forget of an earlier value (`superseded_only`)
            "retract_stale_refusals": 0,
            # memory: a forget that carried its
            # replacement ("forget the old codename, use k9z instead") and was
            # answered as a SUPERSESSION - the old value closed, the new stored
            "retract_updates": 0,
            **{k: 0 for k in panel_mod.COUNTERS},
        }

    async def ensure_collections(self) -> dict[str, str]:
        state = {}
        state[self.cfg.collection_docs] = await self.store.ensure_collection(
            self.cfg.collection_docs, store_mod.DOC_INDEXES
        )
        state[self.cfg.collection_memory] = await self.store.ensure_collection(
            self.cfg.collection_memory, store_mod.MEMORY_INDEXES
        )
        state[self.cfg.collection_episodes] = await self.store.ensure_collection(
            self.cfg.collection_episodes, store_mod.EPISODE_INDEXES
        )
        self.collections_state = state
        return state


ENGINE = Engine()


async def _lifespan(app: FastAPI):
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    cfg = ENGINE.cfg
    # LangSmith/LangChain tracing ships telemetry off the box by default-ish; the
    # platform's whole premise is that nothing leaves the LAN.
    for var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
        os.environ.setdefault(var, "false")

    ENGINE.http = httpx.AsyncClient(timeout=cfg.request_timeout_s)
    ENGINE.store = store_mod.Store(cfg, ENGINE.http)
    ENGINE.encoders = Encoders(cfg, ENGINE.http)
    ENGINE.gateway = Gateway(cfg, ENGINE.http)
    ENGINE.chunker = Chunker(cfg)
    log.info("chunker: %s (%d tokens, %d overlap)", ENGINE.chunker.mode,
             cfg.chunk_tokens, cfg.chunk_overlap)

    try:
        state = await ENGINE.ensure_collections()
        log.info("collections: %s", state)
    except Exception as exc:
        ENGINE.last_error = f"collections: {exc}"
        log.error("could not ensure collections: %s", exc)

    try:
        await ENGINE.gateway.ensure_key()
    except Exception as exc:
        ENGINE.last_error = f"gateway key: {exc}"
        log.error("could not resolve the gateway virtual key: %s", exc)

    ENGINE.graph = MemoryGraph(cfg, ENGINE.store, ENGINE.encoders, ENGINE.gateway)

    if os.environ.get("MEMORY_ORPHAN_MIGRATION", "1").strip().lower() in (
            "0", "false", "no", "off"):
        ENGINE.migration = {"ran": False,
                            "why": "MEMORY_ORPHAN_MIGRATION is off",
                            "orphan_utterances_closed": 0}
    else:
        ENGINE.migration = {"ran": True, **(await close_orphan_utterances(
            cfg, ENGINE.store, log))}

    # --- the write path. It gates itself: `backup_restore_verified` in
    # box2/measurements.json outranks MEMORY_WRITE_PATH_ENABLED, and /health says
    # which of the two decided. The worker is an asyncio task in THIS process, so
    # run_memory.ps1 and the scheduled task that wraps it cover the whole path.
    ENGINE.write = WritePath(cfg, ENGINE.store, ENGINE.encoders, ENGINE.gateway,
                             measurement)
    ENGINE.write.start()

    log.info(
        "memory engine ready on port %s: docs=%s memory=%s generation=%s budget=%d "
        "hops=%d; write path %s (%s)",
        cfg.port, cfg.collection_docs, cfg.collection_memory, cfg.generation_model,
        cfg.max_generation_calls, cfg.max_hops,
        "ENABLED" if ENGINE.write.enabled else "DISABLED", ENGINE.write.reason,
    )
    try:
        yield
    finally:
        if ENGINE.write:
            await ENGINE.write.stop()
        await ENGINE.http.aclose()


app = FastAPI(title="FeiwaAI Box 2 memory engine", version="1.0", lifespan=_lifespan)


# ---------------------------------------------------------------- schemas


class IngestDocument(BaseModel):
    id: str | None = None
    title: str | None = None
    text: str
    source: str | None = None
    # null user_id = SHARED with every user. A real user id = private to them.
    user_id: str | None = None
    valid_from: str | None = None


class IngestRequest(BaseModel):
    documents: list[IngestDocument]
    # Re-ingesting a document replaces its chunks. Documents are rebuildable from
    # source (memory is not), so leaving orphaned chunks behind from a longer
    # earlier version would be the surprising behaviour, not this.
    replace: bool = True


class FactRequest(BaseModel):
    subject: str
    predicate: str
    object: str
    user_id: str
    statement: str | None = None
    valid_from: str | None = None
    source_turn: str | None = None       # read when `source_turn_id` is absent
    source_turn_id: str | None = None    # the queue row's id
    source_span: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    scope: str = "private"
    proposed_by: str = "user"
    adjudicated_by: str | None = None


# ---------------------------------------------------------------- helpers


def _cfg():
    return ENGINE.cfg


def _require_ready():
    if ENGINE.store is None or ENGINE.graph is None:
        raise HTTPException(status_code=503, detail="memory engine still starting")


def _message_text(content: Any) -> str:
    """OpenAI content is a string or a list of parts; both reach this service —
    Open WebUI sends parts when a message has an attachment."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("text")
        )
    return ""


def _resolve_user(body: dict, header_user: str | None) -> str:
    """Who is asking. `user`, then the `X-Feiwa-User` header, then
    `metadata.user_id`, then `feiwa.user_id`, then anonymous.


      `user` (top level)     **SWALLOWED**. LiteLLM consumes it for end-user
                             budget tracking; the backend receives no `user` key.
      `X-Feiwa-User` header  **NOT FORWARDED**. LiteLLM sends its own headers;
                             client headers need `general_settings.
                             forward_client_headers_to_llm_api`, which is off (and
                             is global, so turning it on is not a `kb` decision).
      `metadata`             **CONSUMED** by LiteLLM for its logging.
      `feiwa: {...}`         **FORWARDED VERBATIM** — an unknown top-level key is
                             passed straight through to the backend.
      `extra_body: {"user"}` **ARRIVES AS TOP-LEVEL `user`** — the OpenAI SDK
                             LiteLLM uses unwraps extra_body into the request.

    So a client on the far side of the gateway scopes memory with
    `"feiwa": {"user_id": "..."}` or `"extra_body": {"user": "..."}`; `user` and
    the header work for anything calling 8400 directly. All five are accepted here
    so the service does not care which side of the gateway the caller is on, and
    the answer reports the resolved `feiwa.user_id` so a caller can SEE that its
    identity arrived instead of silently reading the anonymous corpus."""
    return resolve_user_with_source(body, header_user)[0]


def resolve_user_with_source(body: dict, header_user: str | None) -> tuple[str, str]:
    """`(user_id, which channel set it)`.

    """
    for name, candidate in (
        ("body.user", body.get("user")),
        ("header", header_user),
        ("metadata.user_id", (body.get("metadata") or {}).get("user_id")),
        ("metadata.user", (body.get("metadata") or {}).get("user")),
        ("feiwa.user_id", (body.get("feiwa") or {}).get("user_id")),
    ):
        if candidate and str(candidate).strip():
            return str(candidate).strip(), name
    return "anonymous", "none"


def _fact_payload_out(point: dict) -> dict:
    payload = dict(point.get("payload") or {})
    payload["id"] = point.get("id")
    return payload


# ---------------------------------------------------------------- health


@app.get("/health")
async def health():
    cfg = _cfg()
    body: dict[str, Any] = {
        "status": "ok",
        "service": "memory-engine",
        "port": cfg.port,
        "scope": "local",   # a posture label kept from the source deployment, where a host firewall kept the port local; this export binds all interfaces and installs no firewall
        "uptime_seconds": round(time.time() - STARTED, 1),
        "model": MODEL_NAME,
        "chunker": ENGINE.chunker.mode if ENGINE.chunker else None,
        "counters": ENGINE.counters,
        "config": cfg.public(),
    }
    problems = []

    # "The engine answers" and "the engine's dependencies answer" are different
    # claims, so /health makes six loopback calls: Qdrant's readyz, the
    # collection list, both collection infos, the encoders and the gateway.
    # They used to be awaited one after another, and that is the whole cost of
    # this endpoint - measured on this box, warm, with nothing else happening:
    # six sequentially is 96.9 ms median and the same six gathered is 47.3 ms,
    # against an idle /health of 99-103 ms.
    #
    # IT IS NOT THE SUM THAT MATTERS, IT IS THE MULTIPLICATION. Under the
    # 3,000-turn burst of `test_50::test_queue_backpressure` the median goes to
    # 307-332 ms, over a 300 ms budget and at the 3x-idle ceiling the same row
    # asserts - because a saturated event loop makes every one of six
    # resumptions wait, and six waits in a row is six times the penalty.
    # Gathered, the penalty is paid once. Nothing here is cached and nothing is
    # stale: a degraded dependency is still reported on the very next call,
    # which is what a watchdog reads this endpoint for.
    async def _probe_collections():
        out: dict[str, Any] = {}
        issues: list[str] = []
        if ENGINE.store is None:
            issues.append("store not initialised")
            return out, issues
        names = (cfg.collection_docs, cfg.collection_memory)
        try:
            ready, existing = await asyncio.gather(
                ENGINE.store.ready(), ENGINE.store.collections())
            if not ready:
                issues.append(f"qdrant not ready at {cfg.qdrant_url}")
            if any(name not in existing for name in names):
                # Self-heal: the collections are created at startup, but a
                # Qdrant that was down then must not leave the engine broken.
                await ENGINE.ensure_collections()
            # the episodes collection is reported when it exists
            # and created when it does not - an addition, never a reason for
            # the two memory collections' probe to fail
            if cfg.collection_episodes in existing:
                names = names + (cfg.collection_episodes,)
            else:
                try:
                    await ENGINE.store.ensure_collection(
                        cfg.collection_episodes, store_mod.EPISODE_INDEXES)
                    names = names + (cfg.collection_episodes,)
                except Exception as exc:  # noqa: BLE001 - logged, not raised
                    log.warning("health: the episodes collection %s is missing and "
                                "could not be created: %s: %s", cfg.collection_episodes,
                                type(exc).__name__, exc)
            infos = await asyncio.gather(
                *(ENGINE.store.collection_info(name) for name in names))
            for name, info in zip(names, infos):
                out[name] = info or {"name": name, "exists": False}
                out[name]["exists"] = info is not None
                if info is None:
                    issues.append(f"collection {name} missing")
                elif info.get("vector_size") != cfg.embedding_dim:
                    issues.append(
                        f"collection {name} is {info.get('vector_size')}-dim, "
                        f"services.env EMBEDDING_DIM is {cfg.embedding_dim}"
                    )
        except Exception as exc:
            issues.append(f"qdrant: {type(exc).__name__}: {exc}")
        return out, issues

    async def _probe_encoders():
        if not ENGINE.encoders:
            return None
        try:
            return await ENGINE.encoders.health()
        except Exception:  # noqa: BLE001 - reported as "not answering" below
            return None

    async def _probe_gateway():
        if not ENGINE.gateway:
            return False
        try:
            return await ENGINE.gateway.reachable()
        except Exception:  # noqa: BLE001 - one probe never fails the endpoint
            return False

    (collections, collection_problems), enc, gw_ok = await asyncio.gather(
        _probe_collections(), _probe_encoders(), _probe_gateway())
    # HOW this endpoint asked, published like every other build marker on it
    # (`write_path.guards`, `write_path.directive.repairs`): the change above is
    # read at import, so the process serving 8400 keeps answering sequentially
    # until it is restarted, and a latency measurement that could not tell the
    # two builds apart would report the restart as a regression in the engine.
    body["dependency_probes"] = "concurrent"

    # --- collections
    problems.extend(collection_problems)
    body["collections"] = collections

    # --- encoders
    body["encoders"] = {
        "url": cfg.encoders_url,
        "reachable": enc is not None,
        "status": (enc or {}).get("status"),
        "embedding_model": ((enc or {}).get("models", {}).get("embedding") or {}).get("id"),
        "reranker_model": ((enc or {}).get("models", {}).get("reranker") or {}).get("id"),
        "device": (enc or {}).get("device"),
    }
    if enc is None:
        problems.append(
            f"encoders not answering at {cfg.encoders_url} — "
            "start box2/scripts/run_encoders.ps1"
        )

    # --- gateway (probed above, with the rest)
    body["gateway"] = {
        "url": cfg.gateway_url,
        "reachable": gw_ok,
        "generation_model": cfg.generation_model,
        "key": ENGINE.gateway.key_info() if ENGINE.gateway else None,
    }
    if not gw_ok:
        problems.append(f"gateway not answering at {cfg.gateway_url}")

    # --- write path: state, the reason for that state, the queue and
    # the counters. A DISABLED write path is a correct state, not a fault — the
    # gate is the platform design's, and "no memory is being written, and here is
    # why" is exactly what this endpoint owes a human. A worker that was supposed
    # to be running and is not IS a fault.
    if ENGINE.write is not None:
        body["write_path"] = ENGINE.write.stats()
        w = body["write_path"]
        # the panel mirror's mark and counters
        w["panel"] = panel_health_block()
        # The retraction counters live on the ENGINE (they are not the write
        # worker's - a withdrawal never queues anything), so they are merged into
        # the block the writer publishes rather than counted twice.
        directive = w.get("directive")
        if isinstance(directive, dict) and isinstance(directive.get("retract"), dict):
            directive["retract"]["counters"] = {
                k: v for k, v in ENGINE.counters.items()
                if k.startswith("retract_") or k == "facts_retracted"
            }
        if w["enabled"] and w["worker"]["enabled"] and not w["worker"]["running"]:
            problems.append(
                "the write-path worker task is not running — turns are being "
                "queued and nothing is extracting them"
            )
        if w["queue"].get("error"):
            problems.append(f"write queue: {w['queue']['error']}")
    else:
        body["write_path"] = {"enabled": False, "reason": "not initialised"}

    migration = dict(ENGINE.migration or {})
    ids = list(migration.get("ids") or [])
    migration["ids"] = ids[:64]
    if len(ids) > 64:
        migration["ids_truncated"] = len(ids)
    worker_closed = 0
    if ENGINE.write is not None:
        worker_closed = int(ENGINE.write.counters.get(
            "utterances_closed_by_supersession", 0) or 0)
    migration["utterances_closed_by_supersession"] = worker_closed + int(
        ENGINE.counters.get("utterances_closed_by_supersession", 0) or 0)
    body["migration"] = migration

    if ENGINE.last_error:
        body["last_startup_error"] = ENGINE.last_error
    if problems:
        body["status"] = "degraded"
        body["problems"] = problems
    return JSONResponse(body, status_code=200 if not problems else 503)


@app.get("/v1/models")
async def models():
    cfg = _cfg()
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": int(STARTED),
                "owned_by": "feiwa-box2",
                "feiwa": {
                    "kind": "knowledge-base",
                    "path": "explicit knowledge-base path (the architecture) — "
                            "multi-second, never a voice turn",
                    "generation_model": cfg.generation_model,
                    "max_generation_calls": cfg.max_generation_calls,
                    "max_hops": cfg.max_hops,
                    "collections": [cfg.collection_docs, cfg.collection_memory],
                },
            }
        ],
    }


# ---------------------------------------------------------------- chat

HEALTH_PROBE_PROMPTS = {
    "hey how's it going?",
    "hey how’s it going?",
    "test from litellm",
}


def _is_gateway_health_probe(body: dict, messages: list, query: str) -> bool:
    return (
        len(messages) == 1
        and messages[0].get("role") == "user"
        and query.strip().lower() in HEALTH_PROBE_PROMPTS
        # 10 is what LiteLLM sends today; the bound is generous because nobody
        # asks a knowledge base a real question with a 16-token answer budget.
        and int(body.get("max_tokens") or 0) <= 16
        and not body.get("user")
        and not body.get("feiwa")
    )



@app.post("/v1/chat/completions")
async def chat_completions(
    body: dict = Body(...),
    x_feiwa_user: str | None = Header(default=None, alias="X-Feiwa-User"),
):
    _require_ready()
    cfg = _cfg()
    model = str(body.get("model") or MODEL_NAME).split("/")[-1]
    if model.lower() not in MODEL_ALIASES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"model {body.get('model')!r} is not served here. This process serves "
                f"{MODEL_NAME!r} (see GET /v1/models). The gateway registers it as "
                "`kb` -> openai/kb at http://127.0.0.1:8400/v1."
            ),
        )
    messages = body.get("messages") or []
    user_turns = [m for m in messages if m.get("role") == "user"]
    if not user_turns:
        raise HTTPException(status_code=400, detail="no user message to answer")
    query = _message_text(user_turns[-1].get("content")).strip()
    if not query:
        raise HTTPException(status_code=400, detail="the last user message is empty")

    user_id = _resolve_user(body, x_feiwa_user)
    as_of = (body.get("feiwa") or {}).get("as_of") or body.get("as_of")
    log.info("query user=%s as_of=%s stream=%s q=%r", user_id, as_of,
             bool(body.get("stream")), query[:160])

    if _is_gateway_health_probe(body, messages, query):
        ENGINE.counters["health_probes"] += 1
        return {
            "id": f"chatcmpl-kb-probe-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_NAME,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant",
                "content": "memory engine up (gateway health probe: no retrieval, "
                           "no generation call)"}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "feiwa": {"path": "health-probe", "generation_calls": 0,
                      "why": "LiteLLM background health check — see main.py"},
        }

    t0 = time.time()
    try:
        result = await ENGINE.graph.run(query, user_id=user_id, as_of=as_of)
    except Exception as exc:
        ENGINE.counters["query_errors"] += 1
        log.exception("query failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
    took = time.time() - t0

    ENGINE.counters["queries"] += 1
    ENGINE.counters["generation_calls_total"] += result["generation_calls"]
    ENGINE.counters["generation_calls_last_query"] = result["generation_calls"]
    ENGINE.counters["hops_total"] += result["hops"]
    ENGINE.counters["last_query_s"] = round(took, 3)

    if result.get("error"):
        ENGINE.counters["query_errors"] += 1
        raise HTTPException(status_code=502, detail=result["error"])

    feiwa = {
        "path": "kb",
        "user_id": user_id,
        "as_of": result["as_of"],
        "as_of_explicit": result["as_of_explicit"],
        "temporal_clause": result["as_of_phrase"],
        "hops": result["hops"],
        "sub_queries": result["sub_queries"],
        "generation_model": result["generation_model"],
        "generation_calls": result["generation_calls"],
        "generation_call_budget": result["generation_call_budget"],
        "generation_calls_detail": result["generation_call_detail"],
        "evidence_count": len(result["citations"]),
        "citations": result["citations"],
        "trace": result["trace"],
        "timings_ms": result["timings"],
        "collections": [cfg.collection_docs, cfg.collection_memory],
    }
    answer = result["answer"] or "not in the knowledge base"
    response = {
        "id": f"chatcmpl-kb-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }
        ],
        "usage": result["usage"],
        "feiwa": feiwa,
    }
    if not body.get("stream"):
        return response

    # Streaming is a courtesy for chat UIs, not a capability: the graph is not
    # incremental — nothing exists to stream until synthesis has returned — so the
    # answer goes out as one content chunk followed by usage. Open WebUI always
    # asks for a stream, and a 400 there would look like the model is broken.
    async def sse():
        import json as _json

        base = {"id": response["id"], "object": "chat.completion.chunk",
                "created": response["created"], "model": MODEL_NAME}
        yield "data: " + _json.dumps(
            {**base, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                  "finish_reason": None}]}) + "\n\n"
        yield "data: " + _json.dumps(
            {**base, "choices": [{"index": 0, "delta": {"content": answer},
                                  "finish_reason": None}]}) + "\n\n"
        yield "data: " + _json.dumps(
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
             "usage": response["usage"], "feiwa": feiwa}) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


# ---------------------------------------------------------------- ingest


@app.post("/v1/ingest")
async def ingest(req: IngestRequest):
    _require_ready()
    cfg = _cfg()
    if not req.documents:
        raise HTTPException(status_code=400, detail="`documents` is empty")
    t0 = time.time()
    ingested_at = now_iso()

    plan = []
    for doc in req.documents:
        doc_id = doc.id or uuid.uuid4().hex
        pieces = ENGINE.chunker.chunk(doc.text)
        if not pieces:
            raise HTTPException(
                status_code=400, detail=f"document {doc_id!r} has no text to chunk"
            )
        plan.append((doc, doc_id, pieces))

    texts = [p for _, _, pieces in plan for p in pieces]
    vectors: list[list[float]] = []
    # 32 at a time: the encoder service batches internally under a padded-token
    # budget, and a single 200-chunk POST would sit on its one GPU lock for
    # minutes while a chat query waits behind it.
    for i in range(0, len(texts), 32):
        vectors.extend(await ENGINE.encoders.embed(texts[i : i + 32], input_type="document"))
    t_embed = time.time()

    points, per_doc, cursor = [], [], 0
    for doc, doc_id, pieces in plan:
        if req.replace:
            await ENGINE.store.delete_by_filter(
                cfg.collection_docs,
                {"must": [{"key": "doc_id", "match": {"value": doc_id}}]},
            )
        for idx, piece in enumerate(pieces):
            points.append(
                {
                    # Deterministic id: re-ingesting the same chunk of the same
                    # document overwrites it instead of duplicating it.
                    "id": str(uuid.uuid5(DOC_NAMESPACE, f"{doc_id}:{idx}")),
                    "vector": vectors[cursor + idx],
                    "payload": {
                        "doc_id": doc_id,
                        "chunk_index": idx,
                        "chunk_count": len(pieces),
                        "title": doc.title,
                        "source": doc.source,
                        "text": piece,
                        # null == shared with every user. Written EXPLICITLY:
                        # Qdrant's is_null does not match an absent key.
                        "user_id": doc.user_id,
                        "valid_from": doc.valid_from or ingested_at,
                        "valid_to": None,
                        "ingested_at": ingested_at,
                        "tokens": ENGINE.chunker.count(piece),
                    },
                }
            )
        per_doc.append({"doc_id": doc_id, "title": doc.title, "chunks": len(pieces),
                        "user_id": doc.user_id})
        cursor += len(pieces)

    for i in range(0, len(points), 128):
        await ENGINE.store.upsert(cfg.collection_docs, points[i : i + 128])

    ENGINE.counters["ingest_documents"] += len(plan)
    ENGINE.counters["ingest_chunks"] += len(points)
    return {
        "collection": cfg.collection_docs,
        "documents": len(plan),
        "chunks": len(points),
        "chunker": ENGINE.chunker.mode,
        "chunk_tokens": cfg.chunk_tokens,
        "chunk_overlap": cfg.chunk_overlap,
        "embed_ms": round((t_embed - t0) * 1000, 1),
        "total_ms": round((time.time() - t0) * 1000, 1),
        "ingested_at": ingested_at,
        "per_document": per_doc,
    }


# ---------------------------------------------------------------- facts


@app.post("/v1/memory/facts")
async def write_fact(req: FactRequest):
    """Write one fact. **Supersession, not append** (the design review).

    A new assertion about the same `(user_id, subject, predicate)` closes the
    previous one's `valid_to` at the new fact's `valid_from` and points the two at
    each other — one payload write plus one upsert, the "milliseconds" the
    architecture's cost table claims. The old point is never deleted and never
    re-embedded, so "what was true in August" stays answerable in September.

    A back-dated correction (a new fact whose `valid_from` is EARLIER than a fact
    already on file) closes the NEW fact instead, at the existing one's
    `valid_from`. Otherwise the store would hold two overlapping intervals and the
    temporal filter would return both."""
    _require_ready()
    if not req.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required — memory is per-user")
    # The body of this used to live here. It moved to `facts.write_fact_core`
    # unchanged when the extraction worker needed it too: two writers into
    # `feiwa_memory` with the same intentions drift, and the drift would be silent.
    return await write_fact_core(
        _cfg(), ENGINE.store, ENGINE.encoders, ENGINE.counters,
        subject=req.subject,
        predicate=req.predicate,
        object=req.object,
        user_id=req.user_id,
        statement=req.statement,
        valid_from=req.valid_from,
        source_turn_id=req.source_turn_id or req.source_turn,
        source_span=req.source_span,
        confidence=req.confidence,
        scope=req.scope,
        proposed_by=req.proposed_by,
        adjudicated_by=req.adjudicated_by,
    )


async def _read_retractions(cfg, user_id: str, since: str, limit: int) -> dict:
    """



    Utterances are included: a withdrawal closes the fact AND the sentence it
    came from, and when the user's own sentence is the only account of what went
    the caller needs to see it. The caller decides which to name."""
    flt = {"must": [{"key": "user_id", "match": {"value": user_id}},
                    {"key": "retracted", "match": {"value": True}}]}
    points = await ENGINE.store.scroll(cfg.collection_memory, flt,
                                       limit=max(int(limit), 1) * 4)
    rows = []
    for point in points:
        payload = point.get("payload") or {}
        at = str(payload.get("retracted_at") or "")
        if not at or at < since:
            continue
        rows.append({
            "id": point.get("id"),
            "statement": payload.get("statement") or payload.get("text") or "",
            "subject": payload.get("subject"),
            "predicate": payload.get("predicate"),
            "kind": payload.get("kind") or "fact",
            "retracted_at": at,
            "valid_from": payload.get("valid_from"),
            "valid_to": payload.get("valid_to"),
            "fact_ids": payload.get("fact_ids"),
        })
    rows.sort(key=lambda r: r["retracted_at"], reverse=True)
    rows = rows[:int(limit)]
    return {"user_id": user_id, "retracted_since": since, "count": len(rows),
            "collection": cfg.collection_memory, "filter": flt,
            "retractions": rows}


@app.get("/v1/memory/facts")
async def read_facts(
    user_id: str = Query(..., description="memory is per-user; there is no shared memory"),
    as_of: str | None = Query(default=None, description="RFC3339; default now"),
    subject: str | None = None,
    predicate: str | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
    include_utterances: bool = Query(
        default=False,
        description="also return the verbatim sentences stored beside the facts "
                    "(kind: utterance). Off by default: this endpoint is the FACTS "
                    "view — what the user can correct and delete, and what the "
                    "extraction quality measurement scores. A quote is neither.",
    ),
    retracted_since: str | None = Query(
        default=None,
        description="RFC3339. Return this user's WITHDRAWN points — the ones "
                    "`POST /v1/memory/retract` closed — whose `retracted_at` is "
                    "at or after this instant, newest first, instead of the facts "
                    "that are current. The Open WebUI memory filter "
                    "tells every later turn WHICH SUBJECTS the user asked the "
                    "platform to forget, and until this parameter existed it had "
                    "to read Qdrant itself and remember withdrawals in the "
                    "container's own process — which survived a purge and leaked "
                    "one journey's withdrawal into the next. The response echoes "
                    "`retracted_since`, and that echo is how a caller tells this "
                    "build from one that ignored an unknown query parameter and "
                    "answered with the CURRENT facts.",
    ),
):
    """Facts valid at `as_of` — the design review's filter, verbatim.

    """
    _require_ready()
    cfg = _cfg()
    if retracted_since is not None:
        return await _read_retractions(cfg, user_id, retracted_since, limit)
    t = as_of or now_iso()
    # A natural-language `as_of` ("August 2026") is accepted too: the same parser
    # the graph uses, so the API and the chat path can never disagree.
    if as_of and "T" not in as_of:
        parsed, _ = parse_as_of(as_of)
        t = parsed or as_of
    flt = store_mod.memory_filter(user_id, t, subject, predicate,
                                  utterances=include_utterances)
    points = await ENGINE.store.scroll(cfg.collection_memory, flt, limit=limit)
    facts = sorted(
        (_fact_payload_out(p) for p in points),
        key=lambda f: (f.get("valid_from") or ""),
        reverse=True,
    )
    return {"user_id": user_id, "as_of": t, "count": len(facts),
            "collection": cfg.collection_memory, "filter": flt,
            "include_utterances": include_utterances, "facts": facts}


@app.delete("/v1/memory/facts/{fact_id}")
async def retract_fact(fact_id: str, user_id: str = Query(...)):
    """A deletion is a **retraction**: `valid_to` closes at now and `retracted`
    goes true. The point stays.

    """
    _require_ready()
    cfg = _cfg()
    point = await ENGINE.store.get(cfg.collection_memory, fact_id)
    payload = (point or {}).get("payload") or {}
    if not point or payload.get("user_id") != user_id:
        # Same answer for "does not exist" and "belongs to someone else": the
        # second must not be distinguishable from the first.
        raise HTTPException(
            status_code=404, detail=f"no fact {fact_id!r} for user {user_id!r}"
        )
    if payload.get("retracted"):
        return {"id": fact_id, "retracted": True, "valid_to": payload.get("valid_to"),
                "retracted_at": payload.get("retracted_at"), "already": True}
    t = now_iso()
    await ENGINE.store.set_payload(
        cfg.collection_memory, [fact_id],
        {"valid_to": t, "retracted": True, "retracted_at": t, "retracted_by": user_id},
    )
    ENGINE.counters["facts_retracted"] += 1
    cascade = await _cascade_utterances(cfg, user_id, fact_id, t)
    return {"id": fact_id, "retracted": True, "valid_to": t, "retracted_at": t,
            "note": "closed, not deleted — history stays answerable", **cascade}


async def _cascade_utterances(cfg, user_id: str, fact_id: str, t: str) -> dict:
    """

    A quote is kept because of the facts it produced, so deleting a fact takes
    the quote with it **only when the quote has nothing else left to explain**:
    the fact's id is removed from every utterance's `fact_ids`, and an utterance
    whose list BECOMES empty is retracted the same way a fact is — `valid_to`
    closed, `retracted` true, the point kept. That is what makes a deletion
    honest: after it, neither the engine's reading of the sentence nor the
    sentence itself can be recalled, and both are still on file to explain an
    answer the assistant gave last week (the platform design).

    An utterance that was stored with NO facts at all — a first-person sentence
    the extractor produced nothing from, which is the whole point of the pattern
    path — is never touched here: it does not belong to any fact, so no fact
    deletion can orphan it. The user deletes it directly, by its own id, through
    this same endpoint.

    Never raises: a fact the user asked to delete IS deleted, whatever happens to
    the quotes around it."""
    try:
        flt = store_mod.utterances_of_fact_filter(user_id, fact_id)
        scroll = getattr(ENGINE.store, "scroll_all", None) or ENGINE.store.scroll
        points = await scroll(cfg.collection_memory, flt, limit=256)
    except Exception as exc:
        log.warning("utterance cascade could not read for %s: %s", fact_id, exc)
        return {"utterances_updated": [], "utterances_retracted": [],
                "utterance_cascade_error": f"{type(exc).__name__}: {exc}"}

    updated, retracted = [], []
    for point in points:
        payload = point.get("payload") or {}
        remaining = [str(f) for f in (payload.get("fact_ids") or [])
                     if str(f) != str(fact_id)]
        change: dict = {"fact_ids": remaining}
        if not remaining and not payload.get("retracted"):
            change.update({"valid_to": t, "retracted": True, "retracted_at": t,
                           "retracted_by": user_id})
            retracted.append(point["id"])
        else:
            updated.append(point["id"])
        try:
            await ENGINE.store.set_payload(cfg.collection_memory, [point["id"]], change)
        except Exception as exc:
            log.warning("utterance cascade could not write %s: %s", point["id"], exc)
    if retracted or updated:
        log.info("retraction of %s cascaded to %d utterance(s) (%d retracted)",
                 fact_id, len(points), len(retracted))
    return {"utterances_updated": updated, "utterances_retracted": retracted}


# ------------------------------------------------------------ the memory panel


class PanelRow(BaseModel):
    """One row of the user's Open WebUI memory panel, as the Event function read
    it (always the result of a SUCCESSFUL read - a failed one is never a sync)."""

    id: str
    content: str | None = None
    created_by: str | None = None
    feiwa_fact_id: str | None = None
    feiwa_notice: bool | None = None
    updated_at: int | float | None = None


class PanelHint(BaseModel):
    """One `memory.*` event the Event function wrote to its outbox before any
    engine call - `deleted` (Remove), `edited`, `added`, `cleared` (Clear memory).
    Acked once applied or found moot; only an acked hint leaves the outbox."""

    event_id: str
    kind: str
    row_id: str | None = None
    created_at: int | float | None = None


class PanelSyncRequest(BaseModel):
    user_id: str
    rows: list[PanelRow] = Field(default_factory=list)
    hints: list[PanelHint] = Field(default_factory=list)
    # the read-back after ops were applied, so every committed insert is
    # confirmed at once
    confirm: bool = False
    # a user who PAUSED memory: their hints are delivered - taking
    # something away is never refused - and nothing else is synced
    hints_only: bool = False


def panel_health_block() -> dict:
    """`/health` -> `write_path.panel`."""
    return panel_mod.health_block(ENGINE.counters)


@app.post("/v1/memory/panel/sync")
async def panel_sync(req: PanelSyncRequest):
    """

    Open WebUI's memory list is this store's MIRROR, and the engine wins: the
    Event function `feiwa_memory_panel` posts the actor's rows and every pending
    event hint of theirs, and applies what this answers -
    `{ops: {delete, add, notice}, acked, counts, outcomes}`. A Remove is a chat
    forget of that fact, an Edit a supersession, an Add a directive fact, Clear
    memory "forget everything about me, confirmed" up to the click.

    DELETIONS ARE NOT GATED ON THE WRITE PATH, like a withdrawal: a person must be
    able to take something back whatever state the extractor is in. An Add or an
    Edit needs the write path, and answers `retry` - the row kept - while it is
    closed. Scoped to `user_id` on every point: another user's fact is never read,
    closed or edited, and a row carrying one is only removed from this panel."""
    _require_ready()
    user_id = (req.user_id or "").strip()
    if not user_id or user_id.lower() == "anonymous":
        raise HTTPException(status_code=400,
                            detail="user_id is required - memory is per-user")
    return await panel_mod.sync_core(
        _cfg(), ENGINE.store, ENGINE.write, ENGINE.counters,
        user_id=user_id,
        rows=[r.model_dump() for r in req.rows],
        hints=[h.model_dump() for h in req.hints],
        confirm=bool(req.confirm), hints_only=bool(req.hints_only),
        cascade=_cascade_utterances)


# ------------------------------------------------------------- the withdrawal


class RetractRequest(BaseModel):
    """"Forget that" - in the user's own words, not by a point id.

    `DELETE /v1/memory/facts/{id}` has always existed and is unreachable from a
    chat: nobody typing a message has a point id. This is the same retraction
    addressed the way a person addresses it, and every identity channel
    `_resolve_user` knows is accepted for the same reason recall accepts them
    all."""

    user_id: str | None = None
    text: str = ""
    limit: int | None = Field(default=None, ge=1, le=64)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    feiwa: dict | None = None
    # (`chat_id` - the chat a withdrawal was said in, for the withdrawals'
    # own-chat scope - is gone with that scope; a caller that still sends it is
    # not refused, pydantic ignores an unknown key.)


@app.post("/v1/memory/retract")
async def retract_by_text(
    req: RetractRequest,
    x_feiwa_user: str | None = Header(default=None, alias="X-Feiwa-User"),
):
    """Close every current memory of this user's that their withdrawal names.


    **NOT GATED ON THE WRITE PATH**, on purpose, and this is the one place that
    asymmetry is right: the write gate exists because extracted memory exists
    nowhere else (the platform design), and that argument protects WRITES. A
    person must be able to take something back whatever state the extractor is
    in - a platform that can only be told things is not one anybody should tell
    anything private. `_require_ready` is the only precondition, exactly as for
    the by-id retraction.

    Always 200 when the store is up. A withdrawal that matches nothing is
    `count: 0` with `how: "none"`, because "there is nothing here to forget" is an
    answer and not an error - and it is the answer the caller puts on the message.
    """
    _require_ready()
    cfg = _cfg()
    user_id = _resolve_user(
        {"user": req.user_id, "feiwa": req.feiwa}, x_feiwa_user
    )
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(
            status_code=400,
            detail="text is required - a withdrawal is addressed by the user's "
                   "own words",
        )
    if user_id == "anonymous":
        return {"user_id": user_id, "how": "anonymous", "count": 0,
                "retracted": [], "text": text[:300],
                "why": "no identity on this request and there is no shared "
                       "memory, so there is nothing to retract"}
    write = ENGINE.write
    queue = write.queue if write is not None else None
    settled = None
    if write is not None and write.enabled:
        try:
            settled = await write.settle_user(
                user_id, deadline_s=float(getattr(cfg, "retract_settle_s", 8.0)))
        except Exception as exc:  # noqa: BLE001 - a withdrawal is never a 500
            log.warning("retract: could not settle the queue for %s first: %s: %s",
                        user_id, type(exc).__name__, exc)
            settled = {"error": f"{type(exc).__name__}: {exc}"}
    out = await retract_core(
        cfg, ENGINE.store, ENGINE.encoders, ENGINE.counters,
        user_id=user_id,
        text=text,
        limit=req.limit,
        threshold=req.threshold,
        cascade=_cascade_utterances,
    )
    out["settled_first"] = settled
    out["queue"] = record_retraction(queue, user_id, out)
    return out


class UnretractRequest(BaseModel):
    """"No, put that back" - by the ids the withdrawal itself reported."""

    user_id: str | None = None
    ids: list[str] = Field(default_factory=list)
    feiwa: dict | None = None


@app.post("/v1/memory/unretract")
async def unretract(
    req: UnretractRequest,
    x_feiwa_user: str | None = Header(default=None, alias="X-Feiwa-User"),
):
    """

    THE ARGUMENT FOR IT IS ALREADY IN THIS CODEBASE. A retraction CLOSES a point
    and never deletes one - the platform design, so the store can still explain
    an answer it gave last week - and that is precisely what makes an undo
    possible. Until today nothing used it: a withdrawal that took one memory too
    many was permanent, which is the other half of "a person will not tell a
    platform anything private until they can take it back". `POST
    /v1/memory/retract` reports the ids it closed on the same turn; this takes
    them back.

    Scoped to the asking user on every point, by reading the payload before
    writing it: a point that is not theirs is reported as not found and is never
    touched. The withdrawal's bookkeeping is undone with it - the label comes off
    `retracted_labels`, so the writer stops refusing to store it.

    NOT gated on the write path, for the same reason the withdrawal is not: this
    restores what the platform already holds, and a person must be able to correct
    a deletion whatever state the extractor is in."""
    _require_ready()
    cfg = _cfg()
    user_id, channel = resolve_user_with_source(
        {"user": req.user_id, "feiwa": req.feiwa}, x_feiwa_user)
    if user_id == "anonymous":
        raise HTTPException(
            status_code=400,
            detail="no identity on this request, and there is no shared memory")
    ids = [str(i).strip() for i in (req.ids or []) if str(i or "").strip()]
    if not ids:
        raise HTTPException(status_code=400, detail="ids is required")
    reopened, missing, already = [], [], []
    labels: list[str] = []
    for point_id in ids[:64]:
        point = await ENGINE.store.get(cfg.collection_memory, point_id)
        payload = (point or {}).get("payload") or {}
        if not point or payload.get("user_id") != user_id:
            missing.append(point_id)         # the same answer for "not yours"
            continue
        if not payload.get("retracted"):
            already.append(point_id)
            continue
        await ENGINE.store.set_payload(
            cfg.collection_memory, [point_id],
            {"valid_to": None, "retracted": False, "retracted_at": None,
             "retracted_by": None, "unretracted_at": now_iso(),
             "unretracted_by": user_id},
        )
        reopened.append({"id": point_id,
                         "statement": payload.get("statement") or payload.get("text"),
                         "kind": payload.get("kind") or "fact"})
        labels.extend(label_fingerprints([payload.get("statement") or ""], []))
    if labels and ENGINE.write is not None and ENGINE.write.queue is not None:
        try:
            ENGINE.write.queue.clear_retracted_labels(user_id, labels)
        except Exception as exc:  # noqa: BLE001 - the points ARE open again
            log.warning("unretract: could not clear the labels for %s: %s: %s",
                        user_id, type(exc).__name__, exc)
    ENGINE.counters["facts_unretracted"] = (
        ENGINE.counters.get("facts_unretracted", 0) + len(reopened))
    log.info("unretract user=%s (%s) reopened=%d already_open=%d not_found=%d",
             user_id, channel, len(reopened), len(already), len(missing))
    return {"user_id": user_id, "count": len(reopened), "reopened": reopened,
            "already_current": already, "not_found": missing,
            "labels_cleared": sorted(set(labels))}


# ---------------------------------------------------------------- recall


class RecallRequest(BaseModel):
    """What a chat client asks for before a turn goes out.

    Every identity channel `_resolve_user` knows is accepted, for the same reason
    the chat route accepts them all: this endpoint is reached from the Open WebUI
    filter inside the container (`feiwa.user_id`), by hand from loopback
    (`user_id`), and by the tests (either). A caller must never have to know which
    side of the gateway it is on."""

    user_id: str | None = None
    query: str = ""
    max_facts: int | None = Field(default=None, ge=1, le=200)
    max_tokens: int | None = Field(default=None, ge=1, le=100_000)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    mode: str = "auto"
    as_of: str | None = None
    feiwa: dict | None = None


@app.post("/v1/memory/recall")
async def recall(
    req: RecallRequest,
    x_feiwa_user: str | None = Header(default=None, alias="X-Feiwa-User"),
):
    """

    **THIS ROUTE MUST NEVER CALL A MODEL.** It runs on every turn of every
    `primary` chat, so a generation call here would put Box 1's decode
    in front of every message the platform serves. It touches the encoders (8300)
    and Qdrant (6333) and nothing else: `ENGINE.gateway` is not referenced, so
    the gateway, `primary` and Box 1 are all unreachable from this code path by
    construction rather than by intention. `recall.py`'s docstring has the
    arithmetic; `test_40::test_recall_endpoint_latency_and_threshold` has the
    measurement.

    Always 200. A miss — no user, the anonymous user, no current facts, nothing
    above the threshold — is `facts: []` and an empty `prompt_block`, because the
    caller's contract is that a miss changes the outgoing request by zero bytes
    and costs nothing but this call. An exception is the one case that is not a
    miss: it means the encoders or Qdrant are down, and the filter fails open on
    a 5xx exactly as it does on a timeout."""
    _require_ready()
    if req.mode not in ("auto", "all", "retrieval"):
        raise HTTPException(
            status_code=400,
            detail=f"mode must be one of auto|all|retrieval, not {req.mode!r}",
        )
    user_id = _resolve_user(
        {"user": req.user_id, "feiwa": req.feiwa or {}}, x_feiwa_user
    )
    try:
        out = await recall_core(
            _cfg(), ENGINE.store, ENGINE.encoders, ENGINE.chunker.count,
            ENGINE.counters,
            user_id=user_id,
            query=req.query,
            max_facts=req.max_facts,
            max_tokens=req.max_tokens,
            threshold=req.threshold,
            mode=req.mode,
            as_of=req.as_of,
        )
    except Exception as exc:
        log.exception("recall failed for user=%s", user_id)
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")
    log.info(
        "recall user=%s mode=%s facts=%d tokens=%d ms=%.1f q=%r",
        out["user_id"], out["mode"], len(out["facts"]), out["token_estimate"],
        out["latency_ms"], (req.query or "")[:80],
    )
    return out


# ---------------------------------------------------------------- episodes


class EpisodeRecallRequest(BaseModel):

    user_id: str | None = None
    query: str = ""
    exclude_chat_id: str | None = None
    k: int = Field(default=3, ge=1, le=10)
    threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    feiwa: dict | None = None


@app.post("/v1/memory/episodes/recall")
async def episodes_recall(
    req: EpisodeRecallRequest,
    x_feiwa_user: str | None = Header(default=None, alias="X-Feiwa-User"),
):
    """Earlier conversations with this user - episodes, written at each chat's
    idle boundary (`episodes.py`). The recall rules hold: NEVER A MODEL CALL on
    this path (Qdrant and the encoders only), private per user, the current chat
    excluded, always 200 with `episodes: []` on a miss.

    THE ONE-SHOT BACKFILL. A user who has never had an episode written
    gets one backfill of their most recent finished chats from the queue,
    STARTED here in the background (capped, claimed once per user in the queue
    database) - this request answers with what exists now and says so in
    `backfill`."""
    _require_ready()
    user_id = _resolve_user(
        {"user": req.user_id, "feiwa": req.feiwa or {}}, x_feiwa_user
    )
    labels: list = []
    write = ENGINE.write
    if write is not None and user_id and user_id != "anonymous":
        try:
            labels = write._active_labels(user_id)
        except Exception:  # noqa: BLE001 - a lookup that failed filters nothing
            labels = []
    try:
        out = await recall_episodes_core(
            _cfg(), ENGINE.store, ENGINE.encoders, ENGINE.counters,
            user_id=user_id, query=req.query, exclude_chat_id=req.exclude_chat_id,
            k=req.k, threshold=req.threshold, labels=labels,
        )
    except Exception as exc:
        log.exception("episode recall failed for user=%s", user_id)
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")
    out["backfill"] = None
    if (write is not None and write.enabled and write.queue is not None
            and user_id and user_id != "anonymous" and not out["current_episodes"]):
        state = write.queue.episode_backfill_state(user_id)
        if state is None:
            task = asyncio.create_task(write.backfill_episodes(
                user_id, exclude_chat_id=req.exclude_chat_id))
            write._episode_tasks.add(task)
            task.add_done_callback(write._episode_tasks.discard)
            out["backfill"] = "started"
        else:
            out["backfill"] = "done" if state.get("done_at") else "running"
    log.info("episodes recall user=%s mode=%s episodes=%d top=%s ms=%.1f backfill=%s",
             out["user_id"], out["mode"], len(out["episodes"]), out["top_score"],
             out["latency_ms"], out["backfill"])
    return out


class EpisodeCloseRequest(BaseModel):

    user_id: str | None = None
    chat_ids: list[str] = Field(default_factory=list)
    reason: str = "chat_deleted"
    feiwa: dict | None = None


@app.post("/v1/memory/episodes/close")
async def episodes_close(
    req: EpisodeCloseRequest,
    x_feiwa_user: str | None = Header(default=None, alias="X-Feiwa-User"),
):
    """Close the current episodes of chats this user DELETED.

    THE PRODUCTS' WAY OF MAKING A PAST CONVERSATION STOP SHAPING ANSWERS: "If you
    want it to ignore a specific conversation, you'll need to delete that
    conversation" (OpenAI, Projects); "When you delete a conversation, it's
    removed from your conversation history immediately" (Claude). Open WebUI owns
    the chats, so the filter - which runs inside it - checks each recalled
    episode's chat and asks for this; the engine closes the EPISODE only
    (`valid_to`, `closed_because`) and never the chat's facts or the user's own
    sentences: "Deleting a chat doesn't erase its memories" (OpenAI).

    Idempotent (a closed episode is not closed twice), scoped to the signed-in
    user (another user's chat with the same id is never touched), NOT gated on the
    write path - like a withdrawal it takes something away. Always 200 with
    `count` when the store answers."""
    _require_ready()
    user_id = _resolve_user({"user": req.user_id, "feiwa": req.feiwa or {}}, x_feiwa_user)
    if user_id == "anonymous" or not req.chat_ids:
        return {"user_id": user_id, "count": 0, "closed": [], "chats": {},
                "why": "no signed-in user or no chat named - nothing to close"}
    why = "chat_deleted" if req.reason == "chat_deleted" else "closed_by_client"
    try:
        out = await close_chat_episodes(_cfg(), ENGINE.store, ENGINE.counters,
                                        user_id=user_id, chat_ids=list(req.chat_ids)[:32],
                                        why=why)
    except Exception as exc:
        log.exception("episode close failed for user=%s", user_id)
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")
    log.info("episodes close user=%s chats=%s closed=%d (%s)", user_id,
             ",".join(sorted(out["chats"]))[:200], out["count"], why)
    return {"user_id": user_id, **out}


# ---------------------------------------------------------------- write path


class ObserveTurn(BaseModel):
    user: str = ""
    assistant: str = ""
    ts: str | None = None
    recall_ids: list[str] | None = None
    recall_mode: str | None = None
    directive: bool | None = None
    directive_reason: str | None = None
    documents: list[dict] | None = None
    directive_by: str | None = None
    directive_kind: str | None = None
    carried: str | None = None


class ObserveRequest(BaseModel):
    """What a chat client posts after an exchange finishes.

    Open WebUI calls this from a filter function with exactly this shape; the
    contract is fixed on both sides, so a field added here must stay optional."""
    user_id: str
    chat_id: str | None = None
    path: str = "chat"      # "chat" | "voice"
    turn: ObserveTurn


class FlushRequest(BaseModel):
    chat_id: str | None = None
    user_id: str | None = None


def _require_write_path():
    if ENGINE.write is None:
        raise HTTPException(status_code=503, detail="memory engine still starting")
    if not ENGINE.write.enabled:
        raise HTTPException(
            status_code=503,
            detail={
                "queued": False,
                "reason": "write_path_disabled",
                "why": ENGINE.write.reason,
                "how": "the write path opens only when box2/measurements.json holds "
                       "backup_restore_verified: true (written by "
                       "test_50_memory_write.py::test_backup_and_restore_verified) "
                       "AND services.env MEMORY_WRITE_PATH_ENABLED is true",
            },
        )
    return ENGINE.write


@app.post("/v1/memory/observe", status_code=202)
async def observe(req: ObserveRequest):
    """Accept one finished exchange for later extraction. **Returns in under 50 ms
    and never calls a model** (`test_write_is_asynchronous`,
    `test_write_never_blocks_response`).

    The architecture's first design requirement: "Asynchronous and queued. No user
    waits on a memory write." Everything expensive — the extraction call, the
    conflict check, the adjudication — happens at the idle boundary, in the worker,
    long after this 202 has gone back.

    202 {"queued": true, "queue_depth": n, "chat_id": ...}
    503 {"queued": false, "reason": "backpressure"} at MEMORY_QUEUE_MAX pending."""
    write = _require_write_path()
    user_id = (req.user_id or "").strip()
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required and must be non-empty")
    if user_id.lower() == "anonymous":
        raise HTTPException(
            status_code=400,
            detail="refusing to write memory for `anonymous`: memory on this "
                   "platform is per-user, and there is "
                   "no shared store to put an unattributed turn in",
        )
    if req.path not in ("chat", "voice"):
        raise HTTPException(
            status_code=400,
            detail=f"path must be 'chat' or 'voice', not {req.path!r} — voice turns "
                   "defer extraction unconditionally (the architecture)",
        )
    turn = req.turn.model_dump()
    if not (turn.get("user") or "").strip() and not (turn.get("assistant") or "").strip():
        raise HTTPException(status_code=400, detail="turn carries no text")
    chat_id = (req.chat_id or f"{user_id}:default").strip()
    try:
        queued = write.observe(user_id, chat_id, req.path, turn)
    except ValueError as exc:   # an identity the write path refuses
        raise HTTPException(status_code=400, detail=str(exc))
    except Backpressure as exc:
        write.counters["backpressure_refusals"] += 1
        # 503, not 429: the queue is a resource that is full, and the caller should
        # retry later rather than slow down. Refusing the newest is deliberate —
        # The design review said drop the oldest, and refusing is better on
        # the same reasoning: bounded either way, but visible to the caller causing
        # it instead of silently destroying the exchange that waited longest.
        return JSONResponse(
            {
                "queued": False,
                "reason": "backpressure",
                "detail": str(exc),
                "queue_depth": write.queue.depth(),
                "queue_max": write.opt("queue_max"),
                "chat_id": chat_id,
            },
            status_code=503,
        )
    return JSONResponse(
        {"queued": True, "queue_depth": queued["queue_depth"], "chat_id": chat_id,
         "id": queued["id"], "path": req.path,
         # What the engine decided this turn is, echoed back the way the chat
         # route echoes the resolved user: a client can SEE that its directive was
         # recognised instead of assuming it.
         "directive": queued.get("directive"),
         "retract": queued.get("retract"),
         "unwrapped": queued.get("unwrapped"),
         "secrets_redacted": queued.get("secrets_redacted"),
         # ...and the never-list NUMBERS it masked: the
         # category - `government_id`, `financial_account` - never the value
         "never_saved": queued.get("never_saved") or []},
        status_code=202,
    )


@app.get("/v1/memory/directive")
async def directive_state(chat_id: str = Query(...),
                          user_id: str | None = Query(default=None)):
    """What the last memory DIRECTIVE in this chat actually stored.


    """
    if ENGINE.write is None:
        raise HTTPException(status_code=503, detail="memory engine still starting")
    record = ENGINE.write.last_directive.get(chat_id)
    if record and user_id and record.get("user_id") != str(user_id).strip():
        record = None
    return {"chat_id": chat_id, "found": record is not None, "directive": record}


@app.get("/v1/memory/queue")
async def queue_state(
    chat_id: str | None = Query(default=None),
    state: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
):
    """What is waiting, and why. Read-only.

    `/health` gives the totals; this gives the rows, because "the queue is 2,000
    deep" and "the queue is 2,000 deep and every row says `attempts: 5,
    last_error: connection refused`" are different problems and only the second one
    tells an operator what to do. User text is truncated: this is an operational
    view, not a transcript reader."""
    if ENGINE.write is None:
        raise HTTPException(status_code=503, detail="memory engine still starting")
    if ENGINE.write.queue is None:
        return {"enabled": ENGINE.write.enabled, "reason": ENGINE.write.reason,
                "states": {}, "rows": []}
    import json as _json

    q = ENGINE.write.queue
    rows = []
    if chat_id:
        wanted = [state] if state else ["pending", "processing",
                                        "awaiting_adjudication", "done", "dropped"]
        for st in wanted:
            for r in q.rows_for(chat_id, st)[:limit]:
                turn = _json.loads(r["turn_json"])
                rows.append({
                    "id": r["id"], "user_id": r["user_id"], "chat_id": r["chat_id"],
                    "path": r["path"], "state": r["state"],
                    "enqueued_at": r["enqueued_at"], "attempts": r["attempts"],
                    "last_error": r["last_error"],
                    "user_preview": (turn.get("user") or "")[:120],
                })
    return {
        "enabled": ENGINE.write.enabled,
        "reason": ENGINE.write.reason,
        "states": q.counts(),
        "depth": q.depth(),
        "max": ENGINE.write.opt("queue_max"),
        "awaiting_adjudication": len(q.awaiting_adjudications(chat_id=chat_id)),
        "chat_id": chat_id,
        "rows": sorted(rows, key=lambda r: r["id"]),
    }


@app.post("/v1/memory/flush")
async def flush(req: FlushRequest = Body(default=FlushRequest())):
    """Run the extraction boundary now.

    `{"chat_id": "..."}` forces that one chat whether or not it has gone idle — the
    session-end signal a client sends when the user closes a conversation. `{}` runs
    the ordinary idle boundary across every chat that has reached it, which is what
    the worker does on its own timer.

    Both wait for the work and return what happened per chat, so a caller (and a
    test) can act on the result instead of polling.

    """
    write = _require_write_path()
    return await write.flush(req.chat_id, user_id=req.user_id)


# ---------------------------------------------------------------- test support

# A DELIBERATELY NARROW SURFACE, and the reasoning for it, because an endpoint that
# changes how the write path behaves is exactly the kind of thing that gets left on.
#
# The tests need it because MEMORY_IDLE_SECONDS is 120 s and MEMORY_VOICE_DEFER_SECONDS
# is 900 s: proving that a voice turn is NOT picked up by the idle timer means letting
# the idle timer run, and a two-minute sleep per test is not a suite anybody runs.


def _require_test_header(request: Request, header: str | None):
    if not header:
        raise HTTPException(
            status_code=403,
            detail="this endpoint needs the X-Feiwa-Test-Override header; it is test "
                   "support for box2/tests/test_50_memory_write.py",
        )
    host = (request.client.host if request.client else "") or ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(
            status_code=403,
            detail=f"test overrides are loopback-only; this request came from {host!r}",
        )


@app.post("/v1/memory/test/override")
async def test_override(
    request: Request,
    body: dict = Body(...),
    x_feiwa_test_override: str | None = Header(default=None, alias="X-Feiwa-Test-Override"),
):
    _require_test_header(request, x_feiwa_test_override)
    write = _require_write_path()
    try:
        applied = write.set_overrides(body or {})
    except KeyError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{exc.args[0]!r} is not an overridable tuning value; allowed: "
                   f"{sorted(TUNABLE)}",
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    log.warning("TEST OVERRIDE applied: %s", applied)
    return {"applied": applied, "active": write.overrides}


@app.delete("/v1/memory/test/override")
async def test_override_clear(
    request: Request,
    x_feiwa_test_override: str | None = Header(default=None, alias="X-Feiwa-Test-Override"),
):
    _require_test_header(request, x_feiwa_test_override)
    write = _require_write_path()
    had = write.clear_overrides()
    log.warning("TEST OVERRIDES cleared: %s", had)
    return {"cleared": had, "active": write.overrides}


@app.post("/v1/memory/test/purge")
async def test_purge(
    request: Request,
    body: dict = Body(...),
    x_feiwa_test_override: str | None = Header(default=None, alias="X-Feiwa-Test-Override"),
):
    """Delete QUEUE rows whose chat_id starts with a prefix. The queue only — the
    collections are unreachable from here, and they are the irreplaceable half.

    `user_id`: clears that user's panel state -
    `panel_seen` and the queue rows of their `panel:<user_id>:` chats - so a
    persona purge reaches the mirror. Either or both; one is required."""
    _require_test_header(request, x_feiwa_test_override)
    write = _require_write_path()
    prefix = (body or {}).get("chat_prefix") or ""
    user_id = str((body or {}).get("user_id") or "").strip()
    if not prefix and not user_id:
        raise HTTPException(status_code=400,
                            detail="chat_prefix or user_id is required")
    if user_id == "anonymous":
        raise HTTPException(status_code=400, detail="user_id is required")
    out = write.queue.purge_prefix(prefix) if prefix else {}
    if user_id:
        out["panel"] = write.queue.clear_panel(user_id)
        out["user_id"] = user_id
        # what is LEFT, so a caller can fail loudly instead of assuming
        left = write.queue.panel_counts(user_id)
        out["panel_seen_left"] = left["panel_seen"]
        out["panel_turns_left"] = left["panel_turns"]
        log.warning("PANEL STATE purged for %s: %s", user_id, out["panel"])
    return out


@app.post("/v1/memory/test/purge_retractions")
async def test_purge_retractions(
    request: Request,
    body: dict = Body(...),
    x_feiwa_test_override: str | None = Header(default=None, alias="X-Feiwa-Test-Override"),
):
    """


    Test support, so it is behind the same loopback + header gate as
    `/v1/memory/test/purge`, and it DELETES NOTHING FROM THE COLLECTIONS. The
    retracted points themselves are the test suite's existing per-user Qdrant
    delete; what this clears is the state that a point delete cannot reach - the
    labels, and the writer's in-process directive memo for that user. The
    response says what is LEFT on the listing surface, so a caller can fail
    loudly instead of assuming."""
    _require_test_header(request, x_feiwa_test_override)
    write = _require_write_path()
    user_id = (body or {}).get("user_id") or ""
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required")
    entries = write.queue.retracted_labels_for(user_id)
    labels = [e.get("label") for e in entries if e.get("label")]
    cleared = write.queue.clear_retracted_labels(user_id, labels)
    # The writer's own per-chat memo of what a directive stored, which a Qdrant
    # delete bypasses entirely (`WANTED_ENDPOINT` item 5 in purge_residue.py).
    dropped = [chat for chat, record in list(write.last_directive.items())
               if (record or {}).get("user_id") == user_id]
    for chat in dropped:
        write.last_directive.pop(chat, None)
    episode_state = {}
    if hasattr(write.queue, "clear_episode_state"):
        episode_state = write.queue.clear_episode_state(user_id)
    left, problem = None, ""
    try:
        listing = await _read_retractions(_cfg(), user_id, "", 200)
        left = int(listing.get("count") or 0)
    except Exception as exc:  # noqa: BLE001 - a count, never a 500
        problem = f"{type(exc).__name__}: {exc}"
    log.warning("RETRACTION STATE purged for %s: %d label(s), %d directive "
                "memo(s); %s retracted point(s) still listed", user_id,
                cleared, len(dropped), left if left is not None else "?")
    return {"user_id": user_id, "labels": labels, "labels_cleared": cleared,
            "directive_memos_dropped": len(dropped), "episode_state_cleared": episode_state,
            "retracted_points_left": left, "error": problem}


@app.post("/v1/memory/test/purge_episodes")
async def test_purge_episodes(
    request: Request,
    body: dict = Body(...),
    x_feiwa_test_override: str | None = Header(default=None, alias="X-Feiwa-Test-Override"),
):
    """Empty this user's EPISODES - the points and the queue state behind them.


    Test support, behind the same loopback + header gate as
    `/v1/memory/test/purge_retractions`. The answer says what was found and what
    is LEFT, so a caller can fail loudly instead of assuming."""
    _require_test_header(request, x_feiwa_test_override)
    write = _require_write_path()
    user_id = str((body or {}).get("user_id") or "").strip()
    if not user_id or user_id == "anonymous":
        raise HTTPException(status_code=400, detail="user_id is required")
    cfg = _cfg()
    flt = store_mod.episodes_filter(user_id, current=False)
    found, deleted, left, problem = None, None, None, ""
    try:
        scroll_all = getattr(ENGINE.store, "scroll_all", None)
        if scroll_all is not None:
            points = await scroll_all(cfg.collection_episodes, flt, limit=256)
        else:
            points = await ENGINE.store.scroll(cfg.collection_episodes, flt, limit=4096)
        points = [p for p in points if (p.get("payload") or {}).get("user_id") == user_id]
        found = len(points)
        if found:
            await ENGINE.store.delete_by_filter(cfg.collection_episodes, flt)
        again = (await scroll_all(cfg.collection_episodes, flt, limit=256)
                 if scroll_all is not None
                 else await ENGINE.store.scroll(cfg.collection_episodes, flt, limit=4096))
        left = len([p for p in again if (p.get("payload") or {}).get("user_id") == user_id])
        deleted = found - left
    except Exception as exc:  # noqa: BLE001 - a count, never a 500
        problem = f"{type(exc).__name__}: {exc}"
    state = write.queue.clear_episode_state(user_id)
    rows = write.queue.purge_user_rows(user_id)
    queue_left = write.queue.user_rows(user_id)
    ENGINE.counters["episode_purges"] = ENGINE.counters.get("episode_purges", 0) + 1
    log.warning("EPISODES purged for %s: %s episode point(s) found, %s left; queue %s, "
                "episode state %s; left %s", user_id, found, left, rows, state, queue_left)
    return {"user_id": user_id, "episodes_found": found, "episodes_deleted": deleted,
            "episodes_left": left, "episode_state_cleared": state,
            "queue_rows_deleted": rows, "queue_left": queue_left, "error": problem}


if __name__ == "__main__":  # `python box2/memory/main.py` for a hand start
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("MEMORY_HOST", "0.0.0.0"),
        port=int(os.environ.get("MEMORY_PORT", 8400)),
        log_level="info",
    )

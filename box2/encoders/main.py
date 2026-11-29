"""Box 2 encoder services — FastAPI over CUDA, contract addition box2:8300.

    GET  /health          model ids, device, dtype, VRAM, load times
    GET  /v1/models       OpenAI-shaped list of what this process serves
    POST /v1/embeddings   OpenAI-compatible; 1024-dim, L2-normalised
    POST /v1/rerank       Cohere/Jina-shaped; also served at /rerank


The service binds the loopback address, and the bind IS the control: the in-box
callers and the gateway reach it there. The export installs no firewall, and a
default-deny is not a control when the OS itself creates the rule.



Embeddings go through the gateway as model `embed` (box2/gateway/config.yaml).
Rerank does NOT: LiteLLM's /v1/rerank passthrough for a generic OpenAI-style
server is not something to rely on, so the memory engine calls 8300 directly for
rerank. That asymmetry is deliberate and documented in the README.

ONE GPU, ONE QUEUE, ONE THREAD. Every request takes a single asyncio lock and runs
its GPU work on the process's ONE GPU thread (`GPU`, a one-worker executor from
gpu_thread.py). The card is shared with the extraction/fallback vLLM instance in
WSL; two concurrent encoder batches would buy nothing at the expected 1-2
users and would make peak VRAM a function of arrival timing. Serialised is
predictable.

"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

try:  # started as `uvicorn encoders.main:app --app-dir box2` (run_encoders.ps1)
    from encoders.gpu_thread import GpuThreads
    from encoders.models import EncoderConfig, EncoderStack
except ImportError:  # started from inside box2/encoders
    from gpu_thread import GpuThreads
    from models import EncoderConfig, EncoderStack

log = logging.getLogger("feiwa.encoders")

STACK = EncoderStack()
GPU_LOCK = asyncio.Lock()
# THE one thread every torch/CUDA call in this process runs on: the load, the
# warmup, every embed, rerank and trim. Never `asyncio.to_thread` for GPU work --
# see the module docstring and gpu_thread.py for what each extra thread costs.
GPU_THREADS = 1
GPU = GpuThreads(GPU_THREADS, "gpu")
STARTED = time.time()


def _short(model_id):
    return model_id.split("/")[-1]


def _aliases(stack):
    """Every spelling this service answers to, mapped to ('embedding'|'reranker').

    A client should not have to know whether the gateway rewrote `embed` into
    `Qwen3-Embedding-0.6B` on the way through. LiteLLM sends the segment after
    `openai/`; the memory engine will use the short name; a human curling it will
    type `embed`. All three resolve."""
    cfg = stack.config
    table = {}
    for kind, model_id, extra in (
        ("embedding", cfg.embedding_model, ("embed", "embedding", "embeddings")),
        ("reranker", cfg.reranker_model, ("rerank", "reranker", "reranking")),
    ):
        for name in (model_id, _short(model_id), *extra):
            table[name.lower()] = kind
    return table


def _resolve(model, kind):
    """Validate a requested model name for `kind`, or 400 with the alternatives."""
    if not model:
        return
    table = _aliases(STACK)
    got = table.get(str(model).lower())
    if got != kind:
        raise HTTPException(
            status_code=400,
            detail=(
                f"model {model!r} is not served here as a {kind} model. This process "
                f"serves {STACK.config.embedding_model} (embeddings) and "
                f"{STACK.config.reranker_model} (rerank); see GET /v1/models."
            ),
        )


async def _lifespan(app):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    cfg = STACK.config
    log.info(
        "loading encoders: %s + %s, device=%s dtype=%s cache=%s",
        cfg.embedding_model, cfg.reranker_model, cfg.device, cfg.dtype, cfg.model_dir,
    )
    # On the GPU thread, so the warmup's cuBLAS handle is the one every request
    # reuses rather than a second one on a throwaway thread.
    await GPU.run(STACK.load, log.info)
    log.info(
        "encoders ready on port %s; GPU work on %d thread(s), cuBLAS workspace %s MiB",
        os.environ.get("ENCODERS_PORT", "8300"), GPU_THREADS, STACK.cublas_workspace_mib,
    )
    yield


app = FastAPI(title="FeiwaAI Box 2 encoders", version="1.0", lifespan=_lifespan)


# ---------------------------------------------------------------- schemas


class EmbeddingsRequest(BaseModel):
    input: str | list[str]
    model: str | None = None
    encoding_format: str = "float"
    # Qwen3-Embedding is instruction-aware and ASYMMETRIC: a query carries the
    # "Instruct: ...\nQuery:..." prefix, a document carries nothing. OpenAI's
    # schema has no field for that, so this is the one extension — spelled the
    # way Cohere/Jina spell it, and defaulting to `document` because ingest is
    # the bulk path.
    input_type: str = "document"
    instruction: str | None = None
    # sentence-transformers callers say prompt_name="query"; accept it.
    prompt_name: str | None = None
    dimensions: int | None = None


class RerankRequest(BaseModel):
    query: str
    documents: list[str | dict]
    model: str | None = None
    top_n: int | None = Field(default=None, ge=1)
    return_documents: bool = False
    instruction: str | None = None


# ---------------------------------------------------------------- endpoints


@app.get("/health")
async def health():
    body = {
        "status": "ok" if STACK.ready else "loading",
        "service": "encoders",
        "port": int(os.environ.get("ENCODERS_PORT", 8300)),
        "scope": "local",
        "models": {
            "embedding": {
                "id": STACK.config.embedding_model,
                "loaded": STACK.embed_model is not None,
                "dim": STACK.config.embedding_dim,
                "max_input_tokens": STACK.config.max_len_embed,
            },
            "reranker": {
                "id": STACK.config.reranker_model,
                "loaded": STACK.rerank_model is not None,
                "max_input_tokens": STACK.config.max_len_rerank,
            },
        },
        "batch_size": STACK.config.batch_size,
        "max_batch_tokens": STACK.config.max_batch_tokens,
        "vram_release_above_mib": STACK.config.release_vram_above_mib,
        "load_seconds": STACK.load_seconds,
        "uptime_seconds": round(time.time() - STARTED, 1),
        # `vram` is live and grows with the longest input this process has seen;
        # `vram_at_load` is the stable "what the two models cost" number and is
        # the one box2/measurements.json records.
        "vram": STACK.vram(),
        "vram_at_load": STACK.vram_at_load,
        "gpu_threads": GPU.info(),
        "cublas_workspace_mib": STACK.cublas_workspace_mib,
        "cublas_workspaces_cleared": STACK.cublas_workspaces_cleared,
    }
    body.update(STACK.device_info())
    return JSONResponse(body, status_code=200 if STACK.ready else 503)


@app.get("/v1/models")
async def models():
    now = int(STARTED)
    data = []
    for kind, model_id in (
        ("embedding", STACK.config.embedding_model),
        ("reranker", STACK.config.reranker_model),
    ):
        data.append(
            {
                "id": _short(model_id),
                "object": "model",
                "created": now,
                "owned_by": "feiwa-box2",
                "root": model_id,
                "feiwa": {"kind": kind, "device": STACK.config.device},
            }
        )
    return {"object": "list", "data": data}


@app.post("/v1/embeddings")
async def embeddings(req: EmbeddingsRequest):
    if not STACK.ready:
        raise HTTPException(status_code=503, detail="encoders still loading")
    _resolve(req.model, "embedding")
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    if not texts:
        raise HTTPException(status_code=400, detail="`input` is empty")
    if req.dimensions and req.dimensions != STACK.config.embedding_dim:
        # Qwen3-Embedding supports MRL truncation, but the vector store's
        # collection is created at EMBEDDING_DIM and a shorter vector would be
        # rejected at upsert with a much less obvious error than this one.
        raise HTTPException(
            status_code=400,
            detail=(
                f"dimensions={req.dimensions} — this service serves "
                f"{STACK.config.embedding_dim}-dim vectors (services.env EMBEDDING_DIM) "
                "and the Qdrant collections are created at that size"
            ),
        )
    input_type = (req.prompt_name or req.input_type or "document").lower()
    if input_type not in ("query", "document"):
        raise HTTPException(
            status_code=400,
            detail=f"input_type must be 'query' or 'document', got {input_type!r}",
        )

    t0 = time.time()
    async with GPU_LOCK:
        vectors, prompt_tokens = await GPU.run(
            STACK.embed, texts, input_type, req.instruction
        )
        # Inside the lock: trimming the allocator while another batch is in flight
        # would only make it re-grow, and the cuBLAS workspace clear inside it is
        # only safe while no GEMM can be running.
        await GPU.run(STACK.trim_allocator)
    took = time.time() - t0
    log.info(
        "embeddings n=%d type=%s tokens=%d %.0f ms", len(texts), input_type, prompt_tokens,
        took * 1000,
    )

    if req.encoding_format == "base64":
        payload = [
            base64.b64encode(np.asarray(v, dtype=np.float32).tobytes()).decode()
            for v in vectors
        ]
    elif req.encoding_format == "float":
        payload = vectors
    else:
        raise HTTPException(
            status_code=400,
            detail=f"encoding_format must be 'float' or 'base64', got {req.encoding_format!r}",
        )
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": v}
            for i, v in enumerate(payload)
        ],
        "model": _short(STACK.config.embedding_model),
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }


@app.post("/v1/rerank")
@app.post("/rerank")
async def rerank(req: RerankRequest):
    if not STACK.ready:
        raise HTTPException(status_code=503, detail="encoders still loading")
    _resolve(req.model, "reranker")
    docs = [d if isinstance(d, str) else (d.get("text") or "") for d in req.documents]
    if not docs:
        raise HTTPException(status_code=400, detail="`documents` is empty")

    t0 = time.time()
    async with GPU_LOCK:
        ranked, total_tokens = await GPU.run(
            STACK.rerank, req.query, docs, req.instruction, req.top_n
        )
        await GPU.run(STACK.trim_allocator)
    took = time.time() - t0
    log.info("rerank n=%d tokens=%d %.0f ms", len(docs), total_tokens, took * 1000)

    results = []
    for index, score in ranked:
        row = {"index": index, "relevance_score": score}
        if req.return_documents:
            row["document"] = {"text": docs[index]}
        results.append(row)
    return {
        "object": "list",
        "model": _short(STACK.config.reranker_model),
        "results": results,
        "usage": {"total_tokens": total_tokens, "prompt_tokens": total_tokens},
    }


if __name__ == "__main__":  # `python box2/encoders/main.py` for a hand start
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("ENCODERS_HOST", "127.0.0.1"),
        port=int(os.environ.get("ENCODERS_PORT", 8300)),
        log_level="info",
    )

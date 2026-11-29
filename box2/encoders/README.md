# The encoders service

Embedding and reranking for the whole platform, as one service - on a GPU in
the multi-host layout, on CPU in the quickstart
(`quickstart/Dockerfile.encoders`).

| | |
|---|---|
| Embedding model | `Qwen/Qwen3-Embedding-0.6B` - 1024-dim, L2-normalised, 8192-token inputs |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` - a yes/no cross-encoder, 4096-token pairs |
| Configuration | environment only (`EMBEDDING_MODEL`, `EMBEDDING_DIM`, `RERANKER_MODEL`, the `ENCODERS_*` tuning knobs) - nothing is configured in code |

The models are pulled by `huggingface_hub` into `ENCODERS_MODEL_DIR` on first
boot and reused afterwards; in the quickstart they land in a named volume.

## Endpoints

- `GET /health` - the model ids, the device, the dtype, and the VRAM the two
  models cost. Returns 503 until both models are resident, so a supervisor
  can tell "loading" from "up".
- `GET /v1/models` - OpenAI-shaped; the ids are the short names, and the
  request's `model` field also accepts the full repository id and the
  aliases `embed` / `rerank`. A name that resolves to the *other* model is a
  400, not a silent wrong answer.
- `POST /v1/embeddings` - OpenAI-compatible; `input` is a string or a list.
  One load-bearing extension: `input_type` is `"document"` (default) or
  `"query"`. The embedding model is asymmetric - the model card embeds
  queries with an instruction prefix and documents without one - and there is
  no way to infer which a string is, so ingest defaults to `document` and
  query callers opt in. A `dimensions` value other than `EMBEDDING_DIM` is a
  400 rather than a truncation the vector store would reject later.
- `POST /v1/rerank` (also `POST /rerank`) - Cohere/Jina-shaped: `query`,
  `documents`, optional `top_n`. The score is P(yes) - a softmax over the
  yes/no token logits - not a cosine. Irrelevant documents score near 1e-5
  rather than "somewhat similar", which is the reason a second model earns
  its memory.

## Following the model cards exactly

Two traps the code is built around:

1. The embedding tokenizer already appends its own end-of-text token to
   every input, and that token is the position last-token pooling reads.
   Appending another one by hand moves the card's worked example off target
   and quietly degrades every stored vector - so the service passes text to
   the tokenizer unmodified.
2. Padding is left for both models, so "the last position" is the real last
   token of every row in a batch, and the reranker's thinking suffix is what
   puts the model where the next token is the yes/no answer.

## Through the gateway: `embed` yes, rerank no

The gateway's `embed` role points at this service's embedding endpoint
(see `../gateway/config.yaml`), so the memory engine and the UI get vectors
through the one front door and never learn the port. Reranking is
deliberately **not** a gateway role: the gateway's rerank endpoint is
provider-shaped, so the memory engine - on loopback - calls the rerank
endpoint directly.

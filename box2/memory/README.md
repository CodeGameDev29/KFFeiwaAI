# The memory engine

Per-user memory for the platform: a write path that stores what a user says,
a read path that finds it again on every turn without a model call,
conversation episodes, and the multi-hop document Q&A read graph behind the
`kb` role. It runs as one service (CPU is fine - the model work goes through
the gateway); the quickstart builds and runs it in a container
(`../../quickstart/Dockerfile.memory`), and `../../quickstart/smoke.py`
checks the memory story against a running stack (its `--self-test` runs
against fakes, not this engine).

## The write path

```
POST /v1/memory/observe  (202, no model call, ever)
      |
      v
durable local queue (SQLite) - survives a restart
      |
      v
idle boundary: 120 s without a new turn, or an explicit flush
      |
      v
ONE schema-constrained call to the gateway's `extraction` role, per chat batch
      |
      v
dedup / conflict check (an exact match, or a near-duplicate by embedding
similarity, is a duplicate; a different object is a conflict)
      |
      +-- conflict, or low confidence --+
      |                                  v
      |                    ONE batched call to the gateway's `primary` role
      |                    (commit the new fact / keep the old / keep both /
      |                    discard)
      v
upsert with validity intervals - supersession closes `valid_to`,
never deletes
```

Beside every structured fact the writer stores the user's own sentence
verbatim as an utterance point: a correct fact can still be an unfindable
memory if the user's words never reached the text that gets embedded.

**The gate.** The write path only runs while a small JSON gate file carries
`backup_restore_verified` (the engine re-reads it every 30 s). A fresh
install ships the gate open (`../../quickstart/memory-write-gate.json`).
While the
gate is closed, `observe` and `flush` answer 503 with the reason. Extracted
memory is stored nowhere else, so a verified restore - not a configured
backup - is what opens the path.

## Recall

`recall.py` resolves a query to the facts to inject, in one of three modes:

- `all` - at most 24 current facts, newest first, in a single scroll;
- `retrieval` - embed the query, take 64 candidates, rerank them, drop the
  ones below the score threshold, then cap at 24 facts / 1,200 tokens (the
  embedder's own tokenizer counts the tokens);
- `auto` (the default) - the full list while it fits the cap, retrieval
  beyond it.

Recall makes **no model call** and never raises on a miss: an empty recall
injects nothing (fail-open). It is injected into every turn by the Open
WebUI filter (`../webui/feiwa_memory_filter.py`), which is installed by
`../../quickstart/install_webui_functions.py`.

## Collections

Three Qdrant collections, per-user scoped: `feiwa_docs` (documents),
`feiwa_memory` (facts and utterances), `feiwa_episodes` (conversation
episodes). The names are configurable in the environment
(`quickstart/services.env` shows the public defaults).

## The document Q&A read graph (the `kb` role)

```
parse_query -> retrieve (docs + memory, top 20 each) -> rerank (keep 8)
            -> decide_hop (at most 2) -> synthesize -> respond
```

`synthesize` answers through the gateway's `primary` role with numbered
citations, and answers "not in the knowledge base" when the evidence does
not contain the answer. The generation-call budget is a contention guard,
not a performance knob: a hard cap of 15 calls, enforced at the one place a
call can be made. Measured against the design estimate of 5-15 calls: 1 call
for an answerable question, 3 for an unanswerable one - the cap was never
reached.

## The API

The service's routes (main.py):

- `GET /health` - the write-path state and its reason, the collections, the
  queue depth
- `POST /v1/chat/completions` - the `kb` read graph, OpenAI-shaped
- `POST /v1/ingest` - document ingest into `feiwa_docs`
- `GET` / `POST` / `DELETE` `/v1/memory/facts[/{id}]` - read, write and
  remove facts directly
- `POST /v1/memory/retract`, `POST /v1/memory/unretract` - the withdrawal
  path (a retracted fact is hidden from recall, not deleted)
- `POST /v1/memory/recall` - one recall, as described above
- `POST /v1/memory/observe`, `GET /v1/memory/queue`, `POST /v1/memory/flush`
  - the write path
- `POST /v1/memory/episodes/recall`, `POST /v1/memory/episodes/close` -
  episode recall and closure
- `GET /v1/memory/directive` - the per-user memory directive the UI shows

## The offline story

`python quickstart/smoke.py --self-test` runs the full memory story against
in-process fakes: a fact stated in one chat is extracted, comes back from
recall, and is answered in a brand-new chat - no Docker, no GPU.

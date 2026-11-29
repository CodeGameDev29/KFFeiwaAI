# Architecture

A rewrite of the platform's design record for the public release. It
describes what this repository ships, with generic hardware - "a 32 GB GPU",
"a 64 GB Apple-silicon machine" - instead of any particular host.

## The one idea that drives placement

Every generated token reads the active weights out of memory, so decode
throughput is roughly **memory bandwidth divided by the bytes read per
token**. Placement follows from ranking the machines by bandwidth:

| host (as shipped) | memory bandwidth |
|---|---|
| the 32 GB GPU, `box1/` | 1,792 GB/s |
| the 24 GB GPU, the generation host, `box4/` | 1,008 GB/s |
| the 24 GB GPU, the gateway host, `box2/` | 896 GB/s |
| the 64 GB Apple-silicon machine, `box3/` | 546 GB/s |

The primary chat model therefore lives on the 32 GB GPU even though the
Apple-silicon machine is twice as large: the fastest memory beats the
largest pool. The model itself is a 64-layer hybrid with only 16
full-attention layers, so its KV cache is small: 65,536 bytes per token in
BF16, 32,768 in FP8. A 262K context fits in about 8 GiB of FP8 KV, which is
why a 256K-class context is reachable on a consumer card at all. FP8 KV is
mandatory, not an optimisation, and the context is never configured below
128K, because the model reasons in long context.

## The request path

1. Clients - the Open WebUI (host port 18080 in the quickstart) or any
   OpenAI-compatible client - send to the gateway (host port 14000; the
   gateway's container port is 4000).
2. The client-compat hook rewrites the request into a shape the named
   backend accepts (below).
3. The gateway routes by role name. The chat roles carry a fallback chain -
   `primary` to `primary-box3` to `fallback` - so a chat keeps working when
   the 32 GB GPU is down; clients see the role name, never the topology.
4. Timeouts are ordered outer-to-inner (690 s at the router, 660 s on the
   role, 600 s at the adapter for renders) and renders run with
   `num_retries: 0`: a render is not idempotent, and a retry would be a
   second job in a one-worker queue. Both settings are in
   `box2/gateway/config.yaml`.

## The role names

The export's gateway config (`box2/gateway/config.yaml`) ships these role
names:

| role | what it is |
|---|---|
| `primary` | the 27B chat model on the 32 GB GPU (NInfer, 262,144 context, FP8 KV) |
| `primary-box3` | the warm 27B 4-bit replica on the 64 GB Apple-silicon machine; the engine's context is 49,152 tokens, and the shipped gateway config enforces a lower input ceiling for this role (max_input_tokens: 32768) |
| `fallback` | the local small model - the last resort of the chat chain |
| `extraction` | the memory write path's model (a local small model; never routed to the 32 GB GPU) |
| `kb` | multi-hop document Q&A through the memory engine's read graph |
| `embed` | the encoders' embedding endpoint (1024-dim) |
| `omni` | the 30B omni model on the 64 GB Apple-silicon machine: audio and video understanding, with the 399 s per-engine-call audio ceiling |
| `feiwa-exec`, `feiwa-judge`, `feiwa-plan-q`, `feiwa-fast`, `feiwa-judge-b3` | the coding-seat roles (execution, judging, planning, fast turns); outside every fallback chain |
| `image` | Qwen-Image-2.1 text-to-image on the generation host |
| `image-sdxl-fast` | SDXL + the 8-step Lightning LoRA (fast photoreal images) |
| `image-logo`, `image-icons` | SDXL + the lane's LoRA (logo and icon generation) |
| `video` | Wan 2.2 TI2V-5B text-to-video |

Reranking is deliberately **not** a role: LiteLLM's rerank endpoint is
provider-shaped, so the memory engine (on loopback) calls the encoders'
rerank endpoint directly.

## Memory

Per-user memory has a write path and a read path, in `box2/memory/`.

**Write path** (background, asynchronous): a chat turn is recorded by
`POST /v1/memory/observe` and lands in a durable local queue - no model
call, ever. At the idle boundary (120 s without a new turn, or a flush), the
engine makes **one** schema-constrained call to the `extraction` role per
chat batch. Extracted candidates are deduplicated and checked for conflicts;
a conflict, or low confidence, escalates to **one** batched call to
`primary` (commit the new fact, keep the old one, keep both, or discard).
Facts are upserted with validity intervals - supersession closes
`valid_to`, never deletes. Beside every structured fact the writer stores
the user's own sentence verbatim as an utterance point: a correct triple can
still be an unfindable memory if the user's words never reached the text
that gets embedded. The write path is **gated**: a small JSON gate file must
carry `backup_restore_verified` (re-read every 30 s); while it is false,
observe and flush answer 503. Extracted memory is stored nowhere else, so a
verified restore - not a configured backup - is what opens the path.

**Recall** (synchronous, no model call): `box2/memory/recall.py` resolves a
query to facts in one of three modes - `all` (at most 24 current facts, a
single scroll), `retrieval` (embed, 64 candidates, rerank, drop below the
score threshold, then at most 24 facts / 1,200 tokens), and `auto`, which
uses the full list while it fits the cap and retrieval beyond it. Recall is
injected into every turn by the Open WebUI filter
(`box2/webui/feiwa_memory_filter.py`) with no model call in between, and an
empty recall injects nothing (fail-open).

**Collections** (Qdrant, per-user scoped): `feiwa_docs` (documents),
`feiwa_memory` (facts and utterances), `feiwa_episodes` (conversation
episodes).

**Document Q&A** (the `kb` role): a read graph of
parse-query, retrieve (top 20 from documents and memory each), rerank (keep
8), decide-hop (at most 2) and synthesize - a cited answer, with "not in the
knowledge base" when the evidence does not contain the answer. The budget is
a contention guard, not a performance knob: a hard cap of 15 generation
calls. Measured: 1 call for an answerable question, 3 for an unanswerable
one; the cap was never reached.

## The client-compat hook

`box2/gateway/w5_client_compat.py` is a LiteLLM callback that rewrites
OpenAI-shaped requests into the shapes each backend actually accepts -
measured request by request. It
folds system messages into one leading system message, downgrades forced
tool choices to a shape the engine can guarantee, recovers tool calls that a
backend emits as text, and carries the reasoning-effort allowance for the
27B deployments. It runs on every request through the gateway, on the
quickstart config and on the full one.

## Measured vs assumed

The master table for what this release ships. "Measured on" is a hardware
class, never a host name.

| figure | design estimate | measured | measured on |
|---|---|---|---|
| `primary` decode | 35–70 tokens/s (assuming a virtualisation penalty) | 182–185 tokens/s (NInfer + multi-token prediction); the vLLM path measured 10.16 eager, 65.67 with CUDA graphs | a 32 GB GPU |
| `primary` KV per token | 65,536 bytes (derived from the architecture) | 32,768 bytes in FP8; 8.40 GiB reserved for 262,144 | a 32 GB GPU |
| free VRAM for KV | 12–14 GB | about 545 MiB idle | a 32 GB GPU |
| concurrency at 262K | 1 session | 1.01× on vLLM; the NInfer build serves 2 lanes; a third was refused at start, 326 MiB short | a 32 GB GPU |
| virtualisation penalty (and power) | 20–40% (community figure) | never measured - this table says so rather than assume it | - |
| omni KV | about 98 KB/token, about 390K context (model card) | 6,144 bytes/token; 262K = 1.5 GiB; the context ceiling comes from the position encoding (RoPE), not memory | a 64 GB Apple-silicon machine |
| omni audio per request | about 1 h (model card) | 399 s per engine call; the adapter chunks longer audio | a 64 GB Apple-silicon machine |
| multi-hop document Q&A | 5–15 generation calls | 1 for an answerable question, 3 for an unanswerable one; the cap of 15 was never reached | the full platform |

## Trade-offs, in general terms

- **The gateway is the only front door.** Clients address role names; a
  failed host is a fallback event the client never sees. The model servers
  carry no key, so run them on a private network
  that only the gateway host can reach; clients talk to the gateway alone.
- **No KV quantisation on Apple silicon.** Quantised KV crashed the machine
  under prefill memory pressure there, so the omni machine runs
  full-precision KV - and still fits 262K in 1.5 GiB.
- **No cross-machine VRAM pooling.** Pooling buys capacity, not throughput;
  the decode penalty over the link was estimated at design time at about
  50% (never measured), so one fast machine serves `primary` instead of a
  pool.
- **A 128K context floor.** The model reasons in long context; shorter
  contexts change the answers, not just the length.
- **Memory without a model call.** A per-turn generation call to build
  recall would put the primary model in front of every message; the filter
  path costs about 64 ms instead.
- **The write path is gated on a verified restore**, because extracted
  memory exists nowhere else.
- **Lanes are data** (the generation adapter): a model name selects a
  workflow file plus its checkpoint and LoRAs. Adding a lane is a JSON file
  and its weights, not a code change.
- **A memory watchdog on the omni machine**: `box3/scripts/memguard.py`
  samples `vm_stat` at 1 Hz and SIGKILLs the engine above 48 GiB wired
  before the machine reaches its panic zone.
- **Keys live in the environment; prompt logging is off** at the gateway.

## The quickstart and the full config

`quickstart/gateway.yaml` is a reduced gateway config - the `primary`,
`extraction` and `embed` roles - so the whole non-GPU half of the platform
runs on one host against any OpenAI-compatible backend.
`box2/gateway/config.yaml` is the multi-host config with the full role list.
Both load the same client-compat hook. See `quickstart/README.md`.

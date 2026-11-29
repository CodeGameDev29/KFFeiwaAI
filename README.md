# OpenSourceFeiwaAI

OpenSourceFeiwaAI is a self-hosted AI platform: a 27B-class chat model at a
262,144-token context, personal memory that follows you across chats, and
image and video generation - all on hardware you already own, behind one
OpenAI-compatible front door. Clients address role names (`primary`, `embed`,
`omni`, `image`, ...) and never the machine topology: a LiteLLM gateway routes
each role to whichever host serves it, with a fallback chain so a chat keeps
working when one host goes down. Every piece is plain and inspectable - one
serving stack, one gateway config, one memory engine, two adapters - and the
gateway hook, the two adapters and the quickstart ship offline test suites. No cloud account, and no secret in the
tree: the configs read their keys from the environment.

The centre of the project is memory. A fact you state in one chat is stored,
and a brand-new chat answers from it: recall is injected into every turn by a
small always-on path that makes no model call, and the write path extracts,
deduplicates and stores new facts in the background - gated on a verified
backup/restore, so memory is never written faster than it can be recovered.
Every headline number in this project is a measurement taken against its
design estimate, and where the measurement differs from the plan,
`ARCHITECTURE.md` says so.

## See it work

[![Demo: a fact stated in one chat is answered in a brand-new chat](docs/demo.gif)](docs/demo.mp4)

*The quickstart on one machine: a fact said in one chat is answered in a brand-new chat that shares no history
with the first. [Full video (MP4)](docs/demo.mp4).*

## Why use it

**What it helps with**

- **Memory that carries across chats.** A fact you state once ("For the record, I'm allergic to peanuts") is
  extracted, deduplicated and stored for your user, and recalled in any later chat. Recall is injected into each
  turn without an extra model call: about 64 ms per turn on the common path (see "Measured numbers").
- **Coding agents on local models.** Put Claude Code, Codex or an agent SDK in front of a local OpenAI-compatible
  server through LiteLLM and they break in small ways: a system message the model's chat template rejects, a
  forced `tool_choice` the server refuses, several tool calls merged into one unparsable call, a tool call written
  as plain text. The gateway hook (`box2/gateway/w5_client_compat.py`) fixes each of these, with offline tests;
  the system-message and `tool_choice` fixes apply to the model names listed in the hook, so add your own there.
- **One front door for many models.** Clients ask for a role (`primary`, `embed`, `omni`, `image`, ...), never a
  machine. The gateway routes each role (and `primary` falls back to another host when its own is down), so moving
  a model to another machine changes the gateway config, not your clients.
- **Images, video, audio and vision behind OpenAI-style APIs.** The ComfyUI adapter (`box4/`) serves workflows as
  `/v1/images` and `/v1/videos` endpoints; the omni adapter (`box3/`) serves audio, video and image understanding
  on Apple silicon and chunks long media for you.
- **Numbers you can check.** Every headline figure is a measurement placed beside its design estimate
  (`ARCHITECTURE.md`), so you can size your own hardware from results rather than guesses.

**Who it is for**

- You run Open WebUI, or want to, and want ChatGPT-style memory on models you host yourself, with nothing leaving
  your machines.
- You want coding agents or agent SDKs to work against vLLM, Ollama or a llama.cpp server through one gateway.
- You are building a home or small-team AI platform across a few machines (a GPU box, a Mac, a gateway host) and
  want a working, tested reference rather than a diagram.
- You need only one piece: each subsystem stands alone - the memory engine with its filter, the gateway hook, the
  ComfyUI adapter, the omni adapter.

**Who it is not for**

- Anyone after a one-click product. This is a reference implementation taken from one working platform: the
  quickstart runs the memory, gateway and UI half on one host against your own model server, and the GPU model
  servers are set up per machine from their READMEs.
- Hosted or multi-tenant use as it stands: the model servers carry no authentication of their own, so keep them
  on a private network that only the gateway can reach.

## Architecture at a glance

```
  clients
  +--------------------------------------------------------------------+
  |  Open WebUI (host port 18080) - the memory filter runs there       |
  |  any other OpenAI-compatible client (agents, scripts)              |
  +-------------------------------------+------------------------------+
                                      |
                                      v
  +--------------------------------------------------------------------+
  |  gateway (LiteLLM, host port 14000)                                |
  |  the only front door; routes role names, never topology;           |
  |  the client-compat hook rewrites each request per backend          |
  +--+---------------------------+------------------------+------------+
     |                           |                        |
     v                           v                        v
  model servers            encoders (18300)        memory engine (18400)
  chat, omni, image,       embedding + rerank,     per-user facts, recall,
  video                    CPU or GPU              episodes, document Q&A
  (box1/, box3/, box4/)                                     |
                                                            v
                                                    Qdrant (16333)
```

- **The gateway** is the only front door. It routes role names to backends,
  carries a fallback chain for the chat roles, and runs the client-compat
  hook that rewrites OpenAI-shaped requests into what each backend accepts
  (see `ARCHITECTURE.md`).
- **The memory engine** stores per-user facts and episodes in Qdrant and
  serves recall on every turn; the Open WebUI filter calls it. The write path
  is gated on a verified backup/restore.
- **The encoders** serve the embedding and rerank endpoints; the `embed`
  role points at them.
- **The model servers** are ordinary OpenAI-compatible processes: the 27B
  chat model, the omni (audio/video) model, and the image/video renderer
  (ComfyUI behind an adapter).

## Quickstart

`quickstart/` brings up the whole non-GPU half of the platform on one host -
gateway, memory engine, encoders, Open WebUI and Qdrant - and
`quickstart/smoke.py` proves the memory story end to end (a fact stated in one chat is answered in
a new one). It needs any OpenAI-compatible chat server you already run;
`qwen3:4b` from Ollama is the tested default. Start with
`quickstart/README.md`.

## Subsystems

| directory | what it does | how to test it offline |
|---|---|---|
| `box1/` | the serving stack for the `primary` chat model: serve/swap/watchdog scripts, the compatibility chat template, the NInfer artifact record | no CI suite (operational scripts); `python box1/scripts/verify_staged_weights.py --help` shows the artifact checker (stdlib only) |
| `box2/` | the gateway config and client-compat hook, the memory engine, the encoders, the WebUI memory filter | `cd box2 && python -m pytest tests/test_13_w5_client_compat.py -q -m "not integration and not slow"` |
| `box3/` | the omni adapter (audio/video/chat understanding) and its service scripts | the box3 suite, in full below |
| `box4/` | the image/video adapter over ComfyUI, with the lane workflow files | the box4 suite, in full below |
| `quickstart/` | the one-host compose stack: gateway, memory, encoders, WebUI, Qdrant | `python quickstart/check_compose.py` and `python quickstart/smoke.py --self-test` |

The two suites the table refers to, exactly as the CI
(`.github/workflows/ci.yml`) runs them, from the repo root:

```sh
cd box3 && python -m pytest tests/test_17_adapter_probe.py tests/test_18_adapter_fixes.py tests/test_19_audio_length.py tests/test_21_video_audio.py tests/test_22_reasoning_effort.py tests/test_24_max_tokens_clamp.py tests/test_25_video_audio_note.py tests/test_26_system_message_text.py tests/test_31_source_sha.py tests/test_32_sampling_floors.py tests/test_33_image_feature_join.py tests/test_34_image_decode_400.py -q
```

```sh
cd box4 && python -m pytest tests/test_15_adapter.py tests/test_27_loras.py tests/test_32_request_log.py tests/test_34_qwen_image21.py tests/test_oss_kept_lanes.py -q -p tests.inproc_adapter -m "not gpu"
```

The CI installs the pinned dependencies first; the exact steps are in
`CONTRIBUTING.md`.

## Measured numbers

The numbers the release record publishes. Each row is a measurement, not a
design estimate - the estimates, and the verdict on each, are in the
measured-vs-assumed table in `ARCHITECTURE.md`.

| number | value | measured on |
|---|---|---|
| `primary` decode speed | 182–185 tokens/s (with the multi-token-prediction pass) | a 32 GB GPU, on the previous default serving artifact (NOTICE "Alternative builds") |
| full context at FP8 KV | 262,144 tokens; 32,768 bytes of KV per token; 8.40 GiB reserved for the full context | a 32 GB GPU |
| concurrency at full context | one 262K session (1.01× on the vLLM path); the NInfer build serves 2 lanes and refused a third, 326 MiB short | a 32 GB GPU, on the previous default serving artifact |
| memory recall | about 64 ms per turn on the common path, about 221 ms when retrieving, at most 1,200 prompt tokens | the gateway host (a 24 GB GPU) |
| omni audio ceiling | 399 s per engine call (longer audio is chunked); a 262K context costs 1.5 GiB of KV (6,144 bytes per token) | a 64 GB Apple-silicon machine |
| full-platform soak | 2 hours, 720 requests, 0 errors; backup restore of 14/14 endpoints in 0.99 s | the full platform (a 32 GB GPU, a 64 GB Apple-silicon machine and a 24 GB GPU host) |

## What is not included

- **Model weights.** The configs and workflow files name every model they
  expect; `NOTICE` records the repository, revision and file sha256 for each,
  where the tree records them. The default lanes use the stock base models;
  the abliterated / uncensored / heretic variants are documented in the
  "Alternative builds" section of `NOTICE`, each a short swap.
- **Other generation lanes.** Only the generation lanes listed in
  `box4/README.md` ship with this repository.
- **The private fleet's operations records** - scheduled tasks, rollback
  chains, deployment records and measurement logs stay in the private repo.

## Licence

Apache-2.0, in `LICENSE`. The licence each model's card states is in
`NOTICE`.

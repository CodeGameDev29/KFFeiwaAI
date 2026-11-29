# FeiwaAI quickstart (one host)

Everything on this platform that needs no GPU: the LiteLLM gateway (with the
client-compat hook), Open WebUI with the memory filter, the memory engine,
the CPU encoders, and Qdrant - in one compose project (`feiwa-oss`), tested
by one script. The chat model comes from any OpenAI-compatible server you
already run (vLLM, Ollama, llama.cpp server): the platform talks to it
through the gateway's `primary` role and never talks to it directly.

## What you get

| host port | service | what it is |
|---|---|---|
| 18080 | Open WebUI | the UI you sign in to; the memory filter runs here |
| 14000 | gateway | the LiteLLM proxy (roles `primary`, `extraction`, `embed`) |
| 18400 | memory engine | per-user memory: write path, recall, episodes |
| 18300 | encoders | embedding + rerank, CPU, stock 0.6B models |
| 16333 | Qdrant | the vector store |

The memory story: you state a fact in one chat ("For the record, ..."), the
engine stores it, and a NEW chat answers from it - that is what `smoke.py`
proves end to end.

Open WebUI's built-in memory, chat-search, knowledge and notes tools are off
on purpose: with them on, a recall could come from Open WebUI's own stores
instead of the memory engine. `install_webui_functions.py` does that on any
install: it gives the gateway's `primary`, `extraction` and `embed` models an
override row with `meta.builtinTools` all false, and re-running it keeps the
rows. Open WebUI's per-user Memory switch (Settings > Personalization) is the
filter's pause: with it off, the filter stores nothing and recalls nothing
for that user, so leave it on.

## Prerequisites

- Docker with the compose plugin, on one host.
- A local OpenAI-compatible chat server. The simplest working setup is
  Ollama: install it, then `ollama pull qwen3:4b` (used for both the `primary`
  and the `extraction` roles below).
- Roughly 4 GB of free disk for the two 0.6B models the encoders pull on
  first boot (they land in a named volume and are reused afterwards).
- The five host ports above free. They are chosen so this project never
  collides with a running platform, which uses 4000, 8080, 6333 (LAN) and
  8300, 8400 (loopback).

## Run it

```sh
cd quickstart
cp .env.example .env      # then edit .env
docker compose up -d --build
```

1. In `.env`, set the backend: for Ollama the defaults already work
   (`PRIMARY_BASE_URL=http://host.docker.internal:11434/v1`,
   `PRIMARY_MODEL=qwen3:4b`). For vLLM or llama.cpp, point `PRIMARY_BASE_URL`
   at the server's `/v1` URL and `PRIMARY_MODEL` at the served model name.
   Set `LITELLM_MASTER_KEY` and `WEBUI_SECRET_KEY` to any long strings.
2. `docker compose up -d --build`. The first start takes a while: the two
   Dockerfiles build, and the encoders download the models.
3. Wait for health: `docker compose ps` - every service should reach
   `healthy`. The encoders are the slow one on first boot (model download,
   then CPU load).
4. Open http://127.0.0.1:18080 and sign up: the first account is the admin.
   Put that account's e-mail and password in `.env`
   (`WEBUI_ADMIN_EMAIL`, `WEBUI_ADMIN_PASSWORD`).
5. Install the memory filter and the model override rows into Open WebUI
   (idempotent, safe to re-run):

   ```sh
   python install_webui_functions.py
   ```

6. Run the smoke test:

   ```sh
   python smoke.py
   ```

`smoke.py` exits 0 only when all checks pass: the gateway liveliness, a chat
through the gateway, the memory engine health, the filter being active in
Open WebUI, the built-in tool categories being off on the primary model,
and the memory story - a fact stated in one chat is stored, comes back from
the engine's recall, and is answered in a brand-new chat.
Offline, `python smoke.py --self-test` runs the same checks against
in-process fakes (no Docker needed).

## Files

- `docker-compose.yml` - the stack (pinned image tags; the two Python
  services build from the exported modules)
- `gateway.yaml` - the gateway config: the `primary` / `extraction` / `embed`
  roles, keys from the environment, the client-compat callback
- `Dockerfile.memory`, `Dockerfile.encoders` - the two builds (CPU)
- `services.env` - the public defaults the memory engine reads
- `memory-write-gate.json` - opens the write path for a fresh install
- `install_webui_functions.py` - installs the memory filter and the
  built-in-tools-off model override rows (Open WebUI API)
- `smoke.py` - the acceptance run described above
- `check_compose.py` - static check of the compose file (pinned images,
  the five ports, the documented env vars); no Docker runtime needed:
  `python check_compose.py`

## Troubleshooting

- **A chat through the gateway fails.** The gateway reads `PRIMARY_BASE_URL`,
  `PRIMARY_MODEL` and the extraction pair from `.env` through
  `docker-compose.yml` (which passes `openai/<model>` to the gateway).
  `docker compose config gateway` prints the gateway's service definition with
  the environment interpolated, so the values it actually gets are visible from
  the host (no `exec` into the image, no `grep`); then read
  `docker compose logs gateway` for the backend's error.
- **Ollama is unreachable from the containers.** `host.docker.internal`
  resolves on Docker Desktop out of the box; on a plain Linux Docker setup
  add `extra_hosts: ["host.docker.internal:host-gateway"]` to the services
  that need it (gateway). `curl http://host.docker.internal:11434/v1/models`
  from the host shows whether the backend itself answers.
- **A chat in the UI errors before the encoders are healthy.** The `embed`
  role needs the encoders; until they are `healthy`, chat calls that embed
  fail. Wait for `docker compose ps`.
- **`smoke.py` says the function is not found.** Run
  `install_webui_functions.py` first (step 5).
- **The memory story times out.** The fact goes out at the extraction
  boundary; the smoke test forces it with the engine's flush route, then
  polls recall for up to 120 s. A slow backend (small extraction model on
  weak hardware) can exceed that - raise `--recall-timeout`. Check
  `docker compose logs memory` and `docker compose logs gateway` (the
  extraction calls run on the gateway's `extraction` role).
- **The write path says it is off.** The engine reads
  `memory-write-gate.json` (mounted at `/app/memory-write-gate.json`); a
  fresh install ships it open. `curl http://127.0.0.1:18400/health` shows
  the write-path state and its reason.
- **A port is already taken.** Change the host side in `.env`
  (`GATEWAY_PORT`, `WEBUI_PORT`, `QDRANT_PORT`, `ENCODERS_HOST_PORT`,
  `MEMORY_HOST_PORT`) - the container side stays fixed.

# box2 - the gateway, memory, encoders and WebUI

The front door and the always-on half of the platform.

| path | what it is |
|---|---|
| `gateway/config.yaml` | the multi-host gateway config: every role name the platform serves, the fallback chains, the timeouts, the client-compat callback |
| `gateway/w5_client_compat.py` | the client-compat hook: rewrites OpenAI-shaped requests into the shapes each backend accepts |
| `memory/` | the memory engine: the write path (extract, dedup, adjudicate, store), recall, episodes, the document Q&A read graph - see `memory/README.md` |
| `encoders/` | the embedding + rerank service - see `encoders/README.md` |
| `webui/feiwa_memory_filter.py` | the Open WebUI function that injects recall into every turn (recall makes no model call; on a remember turn it asks the local 4B by default, valve `directive_mode`) |
| `webui/feiwa_memory_panel.py`, `webui/openwebui_patch.py` | the memory panel and the Open WebUI install patch |
| `tests/` | the offline gateway suite |

For a single host with no GPU of its own, use `../quickstart/` instead: it is
the same platform with a reduced gateway config
(`../quickstart/gateway.yaml` ships the `primary`, `extraction` and `embed`
roles) and any OpenAI-compatible chat backend. See `../quickstart/README.md`.

Offline test, exactly as the CI runs it (from the repo root):

```sh
cd box2 && python -m pytest tests/test_13_w5_client_compat.py -q -m "not integration and not slow"
```

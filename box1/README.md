# box1 - the `primary` serving stack

The scripts and records for serving the `primary` chat model - a 27B-class
model at a 262,144-token context with an FP8 KV cache - on the platform's
32 GB GPU. The scripts target an Ubuntu environment (the reference setup
runs it under WSL2 on Windows; any Linux host with the GPU works). The
system contract: the model name is exactly `primary`, at `http://<host>:8000/v1`,
bound `0.0.0.0` (box1/scripts/serve_primary.sh).

| path | what it is |
|---|---|
| `scripts/serve_primary.sh` | the serve loop for `primary` (the engine, the context, the KV dtype) |
| `scripts/swap_primary.ps1` | swap the served artifact - or roll back to it - in one script, with dry-run preconditions |
| `scripts/watchdog.ps1` | re-launch `primary` if port 8000 stops answering, or the engine's own health check fails |
| `scripts/verify_staged_weights.py` | byte-check a staged model artifact against the Hugging Face Hub's hashes, before the engine ever loads it (stdlib; `python box1/scripts/verify_staged_weights.py --help`) |
| `scripts/stage_weights_wsl.sh` | copy a staged artifact onto the Linux filesystem and verify it |
| `scripts/setup_wsl_vllm.sh` | install the pinned vLLM inside the distro |
| `scripts/measure_decode.py` | the decode-speed harness - measures, never edits |
| `chat_template.primary.jinja` | the compatibility chat template - it carries the reasoning-effort handling the vendor template lacks |
| `ninfer/README.md` | the NInfer artifact record for `primary`: provenance (repository, revision, file sha256), the NInfer v3 container, the verification method |

No weights are shipped with this directory; the provenance is in
`ninfer/README.md` and the repo's `NOTICE`.

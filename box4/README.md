# box4 - the image and video adapter

An OpenAI-compatible adapter over ComfyUI, on the 24 GB GPU generation host.
The gateway speaks the OpenAI images API to it (the `image*` and `video`
roles); the adapter translates to ComfyUI workflow submissions. ComfyUI runs
on port 8188 (box4/scripts/run_comfyui.ps1), the adapter on 8189
(box4/scripts/run_adapter.ps1). ComfyUI is one worker: the adapter queues and
never refuses.

- **Lanes are data.** A model name selects a workflow JSON in `workflows/`
  plus its checkpoint and LoRAs (adapter/main.py). The shipped lanes are the
  general ones: the Qwen-Image-2.1 text-to-image and reference-image lanes,
  the fast SDXL photoreal lane, the SDXL logo and icon lanes, and the Wan 2.2
  TI2V-5B video lane.
- **Images** come back as `b64_json` PNG. **Video** in two shapes: the
  blocking `POST /v1/images/generations` (whose `b64_json` is MP4 bytes) and
  the async OpenAI Videos shape on `/v1/videos` (202, poll, then content).
- **Optional per-request fields**: `seed`, `reference_image` (a base64 PNG,
  honoured on the Qwen-Image-2.1 lane) and `loras`.
- **Request logs carry the prompt length and a sha - never the prompt text.**

| path | what it is |
|---|---|
| `adapter/main.py` | the adapter (the whole request contract is in its header) |
| `workflows/*.json` | the lane workflow files (the model, the LoRAs, the settings - as data) |
| `scripts/run_comfyui.ps1` | starts ComfyUI |
| `scripts/run_adapter.ps1` | starts the adapter |
| `scripts/register_with_gateway.py` | registers the `image` role with a gateway that does not have it yet (the shipped gateway config already lists every lane) |
| `tests/` | the offline suite (runs against an in-process adapter, no GPU) |

Model provenance for the workflow files (checkpoint and LoRA names, the
upstream repositories, the card licences) is in the repo's `NOTICE`.

Offline test, exactly as the CI runs it (from the repo root):

```sh
cd box4 && python -m pytest tests/test_15_adapter.py tests/test_27_loras.py tests/test_32_request_log.py tests/test_34_qwen_image21.py tests/test_oss_kept_lanes.py -q -p tests.inproc_adapter -m "not gpu"
```

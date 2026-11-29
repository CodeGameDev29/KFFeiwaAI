# box3 - the omni adapter

An OpenAI-compatible adapter over the 30B omni model (a 4-bit MLX build,
served by mlx-vlm 0.6.17, pinned) on the 64 GB Apple-silicon machine. It
serves the `omni` role: chat with audio and video understanding. The model
and its revision are pinned in `scripts/setup_omni.sh`; the adapter's
contract endpoint is port 8001 (box3/scripts/run_omni.sh).

What the adapter does about long media (box3/adapter/main.py):

- Audio is capped at **399 s per engine call** - the Parakeet encoder in the
  runtime allows 5,000 positions at 12.5/s, and 400 s fails at 5,001. Longer
  audio is cut at the quietest point and chunked into 300 s segments.
- Video is cut into 120 s segments.
- Long media can also run as a job instead of one blocking request.

| path | what it is |
|---|---|
| `adapter/main.py`, `adapter/engine.py` | the adapter and its engine wrapper |
| `scripts/setup_omni.sh` | installs the pinned runtime and downloads the pinned model revision |
| `scripts/install_service.sh` | registers the launchd services (adapter, engine, the `primary` replica, memguard) |
| `scripts/run_omni.sh` | starts the engine and the adapter |
| `scripts/memguard.py` | a memory watchdog: samples `vm_stat` at 1 Hz and SIGKILLs the engine above 48 GiB wired, before the machine reaches its panic zone |
| `scripts/register_with_gateway.py` | registers the `omni` role with the gateway |
| `launchd/*.template` | the launchd service templates |

The machine also serves the `primary-box3` replica (the warm 27B 4-bit
fallback for the chat chain) - its service template is in `launchd/`.

Offline test, exactly as the CI runs it (from the repo root):

```sh
cd box3 && python -m pytest tests/test_17_adapter_probe.py tests/test_18_adapter_fixes.py tests/test_19_audio_length.py tests/test_21_video_audio.py tests/test_22_reasoning_effort.py tests/test_24_max_tokens_clamp.py tests/test_25_video_audio_note.py tests/test_26_system_message_text.py tests/test_31_source_sha.py tests/test_32_sampling_floors.py tests/test_33_image_feature_join.py tests/test_34_image_decode_400.py -q
```

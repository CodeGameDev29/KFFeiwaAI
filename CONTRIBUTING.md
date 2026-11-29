# Contributing

The CI (`.github/workflows/ci.yml`) must stay green: every push and pull
request runs the offline suites below, and a change that turns one red is not
ready. The suites are fully offline - no GPU, no network, no live services.

Run them from a checkout of this repo (Python 3.12, as the CI uses):

```sh
python -m pip install --upgrade pip
pip install pytest pillow opencv-python-headless
pip install -r box2/memory/requirements.txt
pip install -r box2/encoders/requirements.txt
```

Then, from the repo root:

```sh
cd box3 && python -m pytest tests/test_17_adapter_probe.py tests/test_18_adapter_fixes.py tests/test_19_audio_length.py tests/test_21_video_audio.py tests/test_22_reasoning_effort.py tests/test_24_max_tokens_clamp.py tests/test_25_video_audio_note.py tests/test_26_system_message_text.py tests/test_31_source_sha.py tests/test_32_sampling_floors.py tests/test_33_image_feature_join.py tests/test_34_image_decode_400.py -q
```

```sh
cd box4 && python -m pytest tests/test_15_adapter.py tests/test_27_loras.py tests/test_32_request_log.py tests/test_34_qwen_image21.py tests/test_oss_kept_lanes.py -q -p tests.inproc_adapter -m "not gpu"
```

```sh
cd box2 && python -m pytest tests/test_13_w5_client_compat.py -q -m "not integration and not slow"
```

And the quickstart's offline checks (no Docker needed):

```sh
python quickstart/check_compose.py
python quickstart/smoke.py --self-test
```

`quickstart/check_compose.py` keeps the compose file honest - pinned image
tags, the
five host ports, and every environment variable documented in
`quickstart/.env.example`; `smoke.py --self-test` runs the full quickstart
checklist, including the memory story, against in-process fakes.

Rules of thumb:

- Keep the suites offline: a test that needs a live endpoint does not run in
  CI.
- New measured numbers go in the measured-vs-assumed table in
  `ARCHITECTURE.md`, with the hardware class they were taken on.
- Model provenance (repository, revision, file sha256, the card's licence)
  belongs in `NOTICE`.

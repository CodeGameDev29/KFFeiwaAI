"""Box 3 engine launcher — `mlx_vlm.server` with Box 3's video sampling policy.



After any mlx-vlm upgrade, re-measure the video-sampling scaling and the
context-window memory growth before serving.
"""
import functools
import gc
import importlib
import inspect
import logging
import os
import sys
import threading

import mlx.core as mx

# `mlx_vlm/__init__.py` exports a *function* called `generate`, which shadows the
# `mlx_vlm.generate` subpackage for dotted imports; go through the import system.
video_mod = importlib.import_module("mlx_vlm.generate.video")
openai_routes = importlib.import_module("mlx_vlm.server.openai")
main = importlib.import_module("mlx_vlm.server").main

NATIVE = os.environ.get("OMNI_VIDEO_NATIVE", "0") == "1"
MAX_FRAMES = int(os.environ.get("OMNI_VIDEO_MAX_FRAMES", "64"))
# mlx-vlm 0.6.17 raises "Efficient video sampling is not implemented for Nemotron Omni
# yet" whenever the model's video_pruning_rate (0.7 in config.json) is > 0, although the
# temporal video embedder itself is implemented. 0 = no EVS pruning: every sampled frame
# pair costs its full ~256 tokens (≈128/frame) instead of ~30% of that.
PRUNING_RATE = float(os.environ.get("OMNI_VIDEO_PRUNING_RATE", "0"))

_orig_handles = video_mod.processor_handles_video
_orig_resolve = video_mod.resolve_video_inputs


def processor_handles_video(processor) -> bool:
    if _orig_handles(processor):
        return True
    if not NATIVE:
        return False
    method = getattr(processor, "process", processor)
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "videos" in params and "NemotronHNanoOmni" in type(processor).__name__


def resolve_video_inputs(processor, videos=None, *, images=None, fps=2.0, max_frames=16):
    cap = MAX_FRAMES if MAX_FRAMES > 0 else max_frames
    return _orig_resolve(processor, videos, images=images, fps=fps, max_frames=cap)


video_mod.processor_handles_video = processor_handles_video
video_mod.resolve_video_inputs = resolve_video_inputs
openai_routes.resolve_video_inputs = resolve_video_inputs

# Second gap on the native path: the Nemotron image processor computes video patch
# targets from PIL attributes (`img.width`), but `load_video` hands it a uint8
# (T, C, H, W) numpy array. Upstream's own frames fallback converts exactly this way
# (mlx_vlm/generate/video.py: Image.fromarray(np.transpose(frame, (1, 2, 0)))).
_proc_mod = importlib.import_module(
    "mlx_vlm.models.nemotron_h_nano_omni.processing_nemotron_h_nano_omni")
_Processor = _proc_mod.NemotronHNanoOmniProcessor
_orig_call = _Processor.__call__


def _frames_to_pil(videos):
    import numpy as np
    from PIL import Image

    out = []
    for v in (videos if isinstance(videos, (list, tuple)) else [videos]):
        if isinstance(v, Image.Image):
            out.append(v)
            continue
        arr = np.asarray(v)
        if arr.ndim == 3:
            arr = arr[None]
        for f in arr:
            if f.ndim == 3 and f.shape[0] in (1, 3, 4) and f.shape[-1] not in (1, 3, 4):
                f = np.transpose(f, (1, 2, 0))
            if f.dtype != np.uint8:
                f = np.clip(f, 0, 255).astype(np.uint8)
            out.append(Image.fromarray(np.ascontiguousarray(f)))
    return out


def _processor_call(self, images=None, text=None, videos=None, audio=None, **kwargs):
    if videos is not None and NATIVE:
        videos = _frames_to_pil(videos)
    return _orig_call(self, images=images, text=text, videos=videos, audio=audio, **kwargs)


_Processor.__call__ = _processor_call

_model_mod = importlib.import_module(
    "mlx_vlm.models.nemotron_h_nano_omni.nemotron_h_nano_omni")
_orig_model_init = _model_mod.Model.__init__


def _model_init(self, *args, **kwargs):
    _orig_model_init(self, *args, **kwargs)
    if NATIVE:
        self.video_pruning_rate = PRUNING_RATE


_model_mod.Model.__init__ = _model_init

# ---------------------------------------------------------------- two images of different sizes
import hashlib as _hashlib

IMAGE_FEATURE_JOIN_WANTED = os.environ.get("OMNI_IMAGE_FEATURE_JOIN", "1") == "1"
# sha256 of inspect.getsource() of mlx-vlm 0.6.17's Model.extract_feature and Model._merge_features.
_EXTRACT_FEATURE_SHA = "1205bd9ee0d61878f436cb41cf0b8c045a8f15cd0cc70b5c48f08e2fd9392947"
_MERGE_FEATURES_SHA = "5115cac5cfe67581cb47f06c4f4b11a55464aa54f2aa118eebfd848925f7a7a1"
_orig_extract_feature = _model_mod.Model.extract_feature


def join_image_features(feats):
    """Per-image features (1, N_i, D) -> one array `_merge_features` accepts.

    All shapes equal (or nothing to join): upstream's own `mx.concatenate(feats, axis=0)`, unchanged. Otherwise
    the images are joined along the token axis into (1, sum N_i, D), in their order."""
    feats = list(feats)
    if not feats or all(f.shape == feats[0].shape for f in feats):
        return mx.concatenate(feats, axis=0)
    return mx.concatenate([f.reshape(-1, f.shape[-1]) for f in feats], axis=0)[None]


@functools.wraps(_orig_extract_feature)
def _extract_feature_joined(self, pixel_values):
    if isinstance(pixel_values, (list, tuple)):
        return join_image_features([self._extract_feature_single(pv) for pv in pixel_values])
    return _orig_extract_feature(self, pixel_values)


def _source_sha(fn) -> "str | None":
    try:
        return _hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
    except (OSError, TypeError):
        return None


def _install_image_feature_join() -> str:
    if not IMAGE_FEATURE_JOIN_WANTED:
        return "OFF (OMNI_IMAGE_FEATURE_JOIN=0)"
    if (_source_sha(_orig_extract_feature) != _EXTRACT_FEATURE_SHA
            or _source_sha(_model_mod.Model._merge_features) != _MERGE_FEATURES_SHA
            or not hasattr(_model_mod.Model, "_extract_feature_single")):
        logging.getLogger("box3.engine").warning(
            "[box3 engine] image feature join NOT installed: this mlx-vlm's Nemotron omni extract_feature/"
            "_merge_features are not the 0.6.17 code it was written against; re-read them before re-pinning")
        return "OFF (upstream code differs from mlx-vlm 0.6.17)"
    _model_mod.Model.extract_feature = _extract_feature_joined
    return "ON"


IMAGE_FEATURE_JOIN = _install_image_feature_join()

# ---------------------------------------------------------------- per-request peak memory
#
# `mx.get_peak_memory()` is a process-lifetime high-water mark, so the engine's
# `timings.peak_memory` never falls once a big prompt has been served, and a test that
# compares an 8K run against a 64K run sees no difference at all (a silently vacuous
# guard). Reset the counter as each request enters the generator, but ONLY when it is the
# only request in flight — with concurrent requests a reset would attribute one request's
# peak to another, and under-reporting is the dangerous direction here.

RESET_PEAK = os.environ.get("OMNI_RESET_PEAK_MEMORY", "1") == "1"

_gen_mod = importlib.import_module("mlx_vlm.server.generation")
# NOTE: `importlib.import_module("mlx_vlm.server.runtime")` returns the *module*, whose
# globals are only the dataclasses plus the singleton; `metrics` is assigned onto the
# ServerRuntime *instance* by mlx_vlm/server/app.py. Reading it off the module silently
# yields None, which disables the reset below without any symptom other than peak numbers
# that never move. Bind the instance.
_runtime = importlib.import_module("mlx_vlm.server.runtime").runtime
_orig_generate = _gen_mod.ResponseGenerator.generate


def _generate_with_peak_reset(self, *args, **kwargs):
    if RESET_PEAK:
        metrics = getattr(_runtime, "metrics", None)
        if metrics is None:
            raise RuntimeError(
                "mlx_vlm.server.runtime.runtime.metrics is missing, so this build cannot tell "
                "whether another request is in flight and per-request peak memory would be "
                "silently wrong. Set OMNI_RESET_PEAK_MEMORY=0 to opt out deliberately."
            )
        # Only when this is the sole request: with concurrent requests a reset would
        # attribute one request's peak to another, and under-reporting is the dangerous
        # direction. mx.get_peak_memory() is a high-water mark, so without this the number
        # never falls and a bytes-per-token guard silently reads zero.
        if getattr(metrics, "_in_flight", 1) <= 1:
            mx.reset_peak_memory()
    return _orig_generate(self, *args, **kwargs)


_gen_mod.ResponseGenerator.generate = _generate_with_peak_reset

# ---------------------------------------------------------------- unload must free the weights

_app_mod = importlib.import_module("mlx_vlm.server.app")
_orig_unload_model_sync = _app_mod.unload_model_sync
_log = logging.getLogger("box3.engine")


@functools.wraps(_orig_unload_model_sync)
def _unload_model_sync_and_release():
    unloaded = _orig_unload_model_sync()
    gc.collect()
    cached = mx.get_cache_memory()
    mx.clear_cache()
    if unloaded or cached:
        _log.info("[box3 engine] unload released %.2f GiB of MLX buffer cache; active now %.2f GiB",
                     cached / 1024**3, mx.get_active_memory() / 1024**3)
    return unloaded


# /unload calls `unload_model_sync()` by its module-global name, so rebinding it here is enough.
_app_mod.unload_model_sync = _unload_model_sync_and_release

# ---------------------------------------------------------------- system messages reach omni as text
_prompt_utils = importlib.import_module("mlx_vlm.prompt_utils")
SYSTEM_AS_TEXT_MODELS = frozenset({"nemotron_h_nano_omni", "nemotronh_nano_omni_reasoning_v3"})
_orig_format_list_with_image_type = _prompt_utils.MessageFormatter._format_list_with_image_type


@functools.wraps(_orig_format_list_with_image_type)
def _format_list_with_image_type_system_as_text(self, prompt, role, *args, **kwargs):
    message = _orig_format_list_with_image_type(self, prompt, role, *args, **kwargs)
    if role == "system" and self.model_name in SYSTEM_AS_TEXT_MODELS and isinstance(prompt, str):
        message["content"] = prompt
    return message


# `format_message` looks the method up on `self` at call time and `get_message_json` builds a new
# MessageFormatter per message, so patching the class reaches every caller (chat, responses,
# anthropic routes alike).
_prompt_utils.MessageFormatter._format_list_with_image_type = _format_list_with_image_type_system_as_text

# ---------------------------------------------------------------- a video goes to the last user turn
_video_turns = threading.local()
_orig_format_message = _prompt_utils.MessageFormatter.format_message
_orig_apply_chat_template = _prompt_utils.apply_chat_template


@functools.wraps(_orig_format_message)
def _format_message_video_last_user_turn(self, prompt, role="user", *args, **kwargs):
    if kwargs.get("video"):
        if role != "user":
            kwargs = {k: v for k, v in kwargs.items() if k != "video"}
        elif getattr(_video_turns, "user_turns_left", None) is not None:
            _video_turns.user_turns_left -= 1
            if _video_turns.user_turns_left > 0:
                kwargs = {k: v for k, v in kwargs.items() if k != "video"}
    return _orig_format_message(self, prompt, role, *args, **kwargs)


def _reaches_format_message_as_user(item):
    if isinstance(item, str):
        return True
    rc = _prompt_utils._get_role_content(item)
    if rc is None:
        return False
    role = rc[0]
    if isinstance(item, dict) and ("tool_calls" in item or "tool_call_id" in item):
        return False
    return role == "user"


@functools.wraps(_orig_apply_chat_template)
def _apply_chat_template_video_last_user_turn(processor, config, prompt, *args, **kwargs):
    if not (kwargs.get("video") and isinstance(prompt, list)):
        return _orig_apply_chat_template(processor, config, prompt, *args, **kwargs)
    _video_turns.user_turns_left = sum(1 for p in prompt if _reaches_format_message_as_user(p))
    try:
        return _orig_apply_chat_template(processor, config, prompt, *args, **kwargs)
    finally:
        _video_turns.user_turns_left = None


_prompt_utils.MessageFormatter.format_message = _format_message_video_last_user_turn
_prompt_utils.apply_chat_template = _apply_chat_template_video_last_user_turn
# The server package and its anthropic routes bound the function by name at import (`from
# ..prompt_utils import apply_chat_template`), so each binding is replaced too; the OpenAI routes
# resolve `mlx_vlm.server.apply_chat_template` at call time (server/app.py's lambda), which the
# package rebinding covers.
for _mod in (importlib.import_module("mlx_vlm.server"), importlib.import_module("mlx_vlm.server.anthropic")):
    if getattr(_mod, "apply_chat_template", None) is _orig_apply_chat_template:
        _mod.apply_chat_template = _apply_chat_template_video_last_user_turn

if __name__ == "__main__":
    print(f"[box3 engine] mlx-vlm native video path: {'ON' if NATIVE else 'OFF'}; "
          f"video pruning rate: {PRUNING_RATE}; fallback frame cap: {MAX_FRAMES or 'stock'}; "
          f"per-request peak-memory reset: {'ON' if RESET_PEAK else 'OFF'}; "
          f"omni system message as text: ON; video to the last user turn: ON; "
          f"image feature join (mixed sizes): {IMAGE_FEATURE_JOIN}", flush=True)
    sys.exit(main())

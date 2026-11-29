"""Per-request LoRA passthrough on the generation adapter: `loras` on every kept id and both
endpoints. The adapter's section "per-request LoRAs" (box4/adapter/main.py) states the
contract.


  Non-GPU rows run NOW, against this working tree's box4/adapter/main.py imported in-process
  under the adapter's own interpreter (tests/adapter_probe.py) behind the fake ComfyUI, with
  LORAS_DIR pointed at a temporary folder of tiny fixture files that carry real safetensors
  headers in the SDXL, Wan 2.2 A14B, Wan 2.2 5B and unknown layouts (no weights, no GPU,
  no port):
    L1  absent / null / [] `loras` builds the lane's own graph on all five ids, t2i and the
        `image` reference graph, through _build_workflow and through the app
    L2  one SDXL LoRA on image-sdxl-fast = one LoraLoader after the lane's own LoRA, before the
        sampler and both text encoders; strengths as sent, strength_clip defaults to strength
    L3  chain order = request order, after the lane's own LoRA (-fast, -logo, -icons); a
        CLIPSetLastLayer laid out between the LoRA and the encoders gets the chain BEFORE that
        node; every SDXL-family image id gets both chains through the request LoRA
    L4  `video` (5B) is model-only: one LoraLoaderModelOnly before ModelSamplingSD3
    L5  the 400/422 refusal table on both endpoints; nothing queued, no file written, no job
        record after a refusal
    L6  family mismatch both ways and the unknown / non-safetensors header; the header rule on
        every fixture layout (and synthetic FLUX-type headers)
    L7  content neutrality: an arbitrary stem with a valid header loads; the module has no
        keyword/stem filter (AST row)
    L8  /v1/models lists per-lane `loras` with bytes + sha256; files added / removed show up
        without a restart; a cached sha256 is not recomputed while size + mtime are unchanged
    L9  loras_applied on the blocking items and the async records; one log line per applied
        file, never the prompt


"""
import ast
import base64
import hashlib
import json
import math
import os
import re
import shutil
import struct
import time

import pytest

from adapter_probe import PNG_MAGIC, ProbeWorker
from conftest import (ADAPTER_URL, BOX4_DIR, COMFY_DIR, COMFY_PYTHON, REPO_ROOT,
                      WORKFLOWS_DIR, http_json, load_workflow)

ADAPTER_DIR = BOX4_DIR / "adapter"
# The five kept ids, in MODELS order.
KEPT_IDS = ["image", "image-sdxl-fast", "image-logo", "image-icons", "video"]
GEN, VIDEOS = "/v1/images/generations", "/v1/videos"
SUPPLIED_PNG = PNG_MAGIC + b"a supplied reference for the LoRA rows"
REF_RE = re.compile(r"feiwa-ref/ref-[0-9a-f]{32}\.png")
STRENGTH_MAX = 1.5


def _b64(raw):
    return base64.b64encode(raw).decode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------- fixture LoRA files

def write_safetensors(path, tensors, metadata=None, salt=b""):
    header, offset = {}, 0
    for name, shape in tensors.items():
        n = 2 * math.prod(shape)                      # F16; a [] shape is one element
        header[name] = {"dtype": "F16", "shape": list(shape), "data_offsets": [offset, offset + n]}
        offset += n
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset + salt)
    return path


def _lora_pair_keys(base, a, b):
    return {f"{base}.lora_down.weight": a, f"{base}.lora_up.weight": b, f"{base}.alpha": []}


SDXL_TE_AND_UNET = {     # te1 + te2 + kohya SGM UNet keys
    **_lora_pair_keys("lora_te1_text_model_encoder_layers_0_mlp_fc1", [4, 768], [3072, 4]),
    **_lora_pair_keys("lora_te2_text_model_encoder_layers_0_mlp_fc1", [4, 1280], [5120, 4]),
    **_lora_pair_keys("lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k", [4, 2048], [640, 4]),
    **_lora_pair_keys("lora_unet_output_blocks_2_1_transformer_blocks_0_attn1_to_q", [4, 1280], [1280, 4]),
}
SDXL_UNET_ONLY = {       # IconsRedmond / LogoRedmondV2 layout: UNet only, context width 2048
    **_lora_pair_keys("lora_unet_input_blocks_4_1_proj_in", [4, 640], [640, 4]),
    **_lora_pair_keys("lora_unet_middle_block_1_transformer_blocks_0_attn2_to_k", [4, 2048], [1280, 4]),
}
SDXL_DIFFUSERS = {       # SDXL-Lightning layout: diffusers block names
    **_lora_pair_keys("lora_unet_down_blocks_0_downsamplers_0_conv", [4, 320, 3, 3], [320, 4, 1, 1]),
    **_lora_pair_keys("lora_unet_mid_block_attentions_0_transformer_blocks_0_attn2_to_k", [4, 2048], [1280, 4]),
}
SD15_UNET = {            # SD 1.x: context width 768 -> no served family
    **_lora_pair_keys("lora_te_text_model_encoder_layers_0_mlp_fc1", [4, 768], [3072, 4]),
    **_lora_pair_keys("lora_unet_input_blocks_1_1_transformer_blocks_0_attn2_to_k", [4, 768], [320, 4]),
}


def _wan(width, blocks, style="peft"):
    out = {}
    for n in (0, blocks - 1):
        for part in ("self_attn.q", "cross_attn.q", "cross_attn.k"):
            if style == "peft":       # diffusion_model.* lora_A/lora_B
                out[f"diffusion_model.blocks.{n}.{part}.lora_A.weight"] = [2, width]
                out[f"diffusion_model.blocks.{n}.{part}.lora_B.weight"] = [width, 2]
            elif style == "down":     # diffusion_model.* lora_down + alpha
                out.update(_lora_pair_keys(f"diffusion_model.blocks.{n}.{part}", [2, width], [width, 2]))
            else:                     # kohya: lora_unet_blocks_N_*
                out.update(_lora_pair_keys(f"lora_unet_blocks_{n}_{part.replace('.', '_')}",
                                           [2, width], [width, 2]))
        out[f"diffusion_model.blocks.{n}.ffn.0.lora_A.weight" if style == "peft"
            else f"lora_unet_blocks_{n}_ffn_0.lora_down.weight"] = [2, width]
    return out


WAN14 = _wan(5120, 40)
WAN14_DOWN = _wan(5120, 40, "down")
WAN14_KOHYA = _wan(5120, 40, "kohya")
WAN5 = _wan(3072, 30)
UNKNOWN = {"encoder.layer.0.attention.self.query.weight": [4, 4], "pooler.dense.bias": [4]}

# stem -> (tensors, the family the adapter must read off the header)
FIXTURES = {
    "StyleA_SDXL": (SDXL_TE_AND_UNET, "sdxl"),
    "StyleB_SDXL": (SDXL_UNET_ONLY, "sdxl"),
    "StyleC_SDXL": (SDXL_DIFFUSERS, "sdxl"),
    "StyleD_SDXL": (SDXL_TE_AND_UNET, "sdxl"),
    "StyleE_SDXL": (SDXL_UNET_ONLY, "sdxl"),
    # the lanes' own LoRAs (same stems as the graphs load) -> lora_already_in_graph
    "sdxl_lightning_8step_lora": (SDXL_DIFFUSERS, "sdxl"),
    "LogoRedmondV2-Logo-LogoRedmAF": (SDXL_UNET_ONLY, "sdxl"),
    "IconsRedmond": (SDXL_UNET_ONLY, "sdxl"),
    # L7: an arbitrary stem - spaces, (), @, +, any words
    "My LoRA (v2) @home + any words": (SDXL_TE_AND_UNET, "sdxl"),
    # Wan 2.2 A14B in the three key layouts (family-mismatch rows)
    "MotionA_high_noise": (WAN14, "wan22-i2v-a14b"),
    "MotionA_low_noise": (WAN14, "wan22-i2v-a14b"),
    "MotionB_HN_v1": (WAN14_KOHYA, "wan22-i2v-a14b"),
    "MotionB_LN_v1": (WAN14_KOHYA, "wan22-i2v-a14b"),
    "motiond-w22-high-v1": (WAN14_DOWN, "wan22-i2v-a14b"),
    "motiond-w22-low-v1": (WAN14_DOWN, "wan22-i2v-a14b"),
    # Wan 2.2 5B, unknown layouts
    "Tiny5B": (WAN5, "wan22-5b"),
    "Mystery": (UNKNOWN, None),
    "OldSD15": (SD15_UNET, None),
}


def make_loras_dir(folder, stems=None):
    folder.mkdir(parents=True, exist_ok=True)
    for stem, (tensors, _) in FIXTURES.items():
        if stems is None or stem in stems:
            write_safetensors(folder / f"{stem}.safetensors", tensors, {"format": "pt"})
    if stems is None or "NotSafetensors" in stems:
        (folder / "NotSafetensors.safetensors").write_bytes(b"this is not a safetensors file")
    (folder / "put_loras_here").write_bytes(b"")          # as in the real folder; never listed
    return folder


# ---------------------------------------------------------------- non-GPU harness

def _start_worker(adapter_dir, root, loras_dir, workflows_dir=None):
    assert COMFY_PYTHON.exists(), f"{COMFY_PYTHON} missing - the adapter's own interpreter"
    (root / "input").mkdir(parents=True, exist_ok=True)
    (root / "temp").mkdir(parents=True, exist_ok=True)
    return ProbeWorker(COMFY_PYTHON, adapter_dir, fake_comfy=True, workflows_dir=workflows_dir,
                       env={"COMFY_INPUT_DIR": str(root / "input"),
                            "COMFY_TEMP_DIR": str(root / "temp"),
                            "LORAS_DIR": str(loras_dir),
                            "VIDEO_UNLOAD_AFTER_CLIP": "1"})


class _Probe:
    def __init__(self, worker, root, loras):
        self.w, self.root, self.loras = worker, root, loras
        self.input, self.temp = root / "input", root / "temp"

    def files(self):
        return sorted(str(p.relative_to(self.root)).replace("\\", "/")
                      for p in self.root.rglob("*") if p.is_file())

    def wait_no_files(self, timeout=5.0):
        t0 = time.time()
        while self.files() and time.time() - t0 < timeout:
            time.sleep(0.1)
        return self.files()

    def state(self):
        return self.w.request("fake_state")

    def subs(self):
        return self.state()["submissions"]

    def post(self, body, path=GEN):
        status, js, _ = self.w.http("POST", path, body)
        return status, js

    def reset(self):
        self.w.request("fake_reset")
        self.w.request("log", clear=True)
        for d in (self.input, self.temp):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)


@pytest.fixture(scope="module")
def probe_root(tmp_path_factory):
    return tmp_path_factory.mktemp("lora-probe")


@pytest.fixture(scope="module")
def loras_dir(probe_root):
    return make_loras_dir(probe_root / "loras")


@pytest.fixture(scope="module")
def tree(probe_root, loras_dir):
    w = _start_worker(ADAPTER_DIR, probe_root / "tree", loras_dir)
    yield _Probe(w, probe_root / "tree", loras_dir)
    w.close()


@pytest.fixture
def fake(tree):
    tree.reset()
    yield tree
    time.sleep(0.5)
    tree.reset()


def _await_job(p, job_id, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, job, _ = p.w.http("GET", f"{VIDEOS}/{job_id}")
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.2)
    pytest.fail(f"job {job_id} did not finish")


def _graph_of(p, kind):
    hits = [s["graph"] for s in p.subs() if s["kind"] == kind]
    assert len(hits) == 1, f"{len(hits)} {kind} graphs submitted: {[s['kind'] for s in p.subs()]}"
    return hits[0]


def _loras_in(graph):
    return {nid: n for nid, n in graph.items()
            if n["class_type"] in ("LoraLoader", "LoraLoaderModelOnly")}


def _file_sha(p, stem):
    return _sha((p.loras / f"{stem}.safetensors").read_bytes())


# ---------------------------------------------------------------- L1: absent = the lane's own graph

def _expected_lane_graph(spec, prompt, w, h, seed, batch=1, frames=None, reference=None):
    """The graph the lane's own file gives for one request, edited exactly as the adapter does."""
    name = spec.get("reference_workflow") if reference is not None else spec["workflow"]
    wf = load_workflow(name)
    inputs = wf[spec["prompt_node"]]["inputs"]
    if "text" in inputs or "prompt" not in inputs:
        inputs["text"] = prompt + spec.get("prompt_suffix", "")
    else:
        inputs["prompt"] = prompt + spec.get("prompt_suffix", "")
    latent = {"width": w, "height": h, "batch_size": batch}
    if frames is not None:
        latent["length"] = frames
    wf[spec["latent_node"]]["inputs"].update(latent)
    wf[spec["sampler_node"]]["inputs"]["seed"] = seed
    if reference is not None:
        wf[spec["reference_node"]]["inputs"]["image"] = reference
    if spec.get("kind") == "video":
        wf[spec["video_node"]]["inputs"]["fps"] = 24.0
    return wf


@pytest.mark.parametrize("model", KEPT_IDS)
def test_l1_absent_null_empty_build_the_lanes_own_graph(tree, model):
    """Through _build_workflow: no `loras` (absent, None, []) leaves the lane's graph untouched,
    on the t2i graphs and the `image` reference graph."""
    models = tree.w.request("get", name="MODELS")["result"]
    assert model in models, f"{model} is gone from MODELS"
    spec = models[model]
    if model == "video":
        kwargs, size = {"frames": 33}, (640, 384)
    else:
        kwargs, size = {"batch": 1}, (768, 512)
    want = _expected_lane_graph(spec, "a lighthouse at dusk", *size, seed=7, **kwargs)
    got = tree.w.call("_build_workflow", model, "a lighthouse at dusk", *size, seed=7, **kwargs)
    assert json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True), model
    for loras in (None, []):
        got = tree.w.call("_build_workflow", model, "a lighthouse at dusk", *size, seed=7,
                          loras=loras, **kwargs)
        assert json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True), model
    if "reference_workflow" in spec:
        want_ref = _expected_lane_graph(spec, "a lighthouse at dusk", *size, seed=7,
                                        reference="feiwa-ref/REF.png", **kwargs)
        for loras in (None, []):
            got = tree.w.call("_build_workflow", model, "a lighthouse at dusk", *size, seed=7,
                              reference="feiwa-ref/REF.png", loras=loras, **kwargs)
            assert json.dumps(got, sort_keys=True) == json.dumps(want_ref, sort_keys=True), model


@pytest.mark.parametrize("model", KEPT_IDS)
def test_l1_http_graphs_are_the_lanes_own_graphs(fake, model):
    """Through the app: a request without loras submits exactly the lane's own graph."""
    body = {"model": model, "prompt": "a lighthouse at dusk", "seed": 7}
    models = fake.w.request("get", name="MODELS")["result"]
    spec = models[model]
    if model == "video":
        body["frames"] = 33
        want = _expected_lane_graph(spec, "a lighthouse at dusk", 640, 384, seed=7, frames=33)
        kind = "video"
    else:
        want = _expected_lane_graph(spec, "a lighthouse at dusk", 1024, 1024, seed=7, batch=1)
        kind = "image"
    status, ans = fake.post(body)
    assert status == 200, ans
    got = _graph_of(fake, kind)
    assert json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True), model


# ---------------------------------------------------------------- L2: one LoRA on image-sdxl-fast

def _expected_fast(prompt, w, h, seed, workflow="sdxl_lightning_t2i.json", suffix=""):
    wf = load_workflow(workflow)
    wf["2"]["inputs"]["text"] = prompt + suffix
    wf["4"]["inputs"].update({"width": w, "height": h, "batch_size": 1})
    wf["5"]["inputs"]["seed"] = seed
    return wf


@pytest.mark.parametrize("entry,want_model,want_clip", [
    ({"name": "StyleA_SDXL", "strength": 0.8}, 0.8, 0.8),
    ({"name": "StyleA_SDXL.safetensors", "strength": 0.6, "strength_clip": 0.4}, 0.6, 0.4),
    ({"name": "stylea_sdxl", "strength": "1.2"}, 1.2, 1.2),          # case-insensitive, numeric string
    ({"name": "StyleA_SDXL"}, 1.0, 1.0),                             # strength defaults to 1.0
    ({"name": "StyleA_SDXL", "strength": 0, "strength_clip": 1.5}, 0.0, 1.5),
], ids=["defaults-clip", "suffix-and-clip", "case-and-string", "no-strength", "bounds"])
def test_l2_one_lora_on_image_sdxl_fast(fake, entry, want_model, want_clip):
    status, body = fake.post({"model": "image-sdxl-fast", "prompt": "a red fox", "seed": 11,
                              "size": "832x480", "loras": [entry]})
    assert status == 200, body
    graph = _graph_of(fake, "image")
    want = _expected_fast("a red fox", 832, 480, 11)
    want["1000"] = {"class_type": "LoraLoader",                    # after the lane's own LoRA "10"
                    "inputs": {"model": ["10", 0], "clip": ["10", 1],
                               "lora_name": "StyleA_SDXL.safetensors",
                               "strength_model": want_model, "strength_clip": want_clip}}
    want["5"]["inputs"]["model"] = ["1000", 0]
    want["2"]["inputs"]["clip"] = want["3"]["inputs"]["clip"] = ["1000", 1]
    assert graph == want


# ---------------------------------------------------------------- L3: chain order, lane LoRAs

LANES_WITH_LORA = {"image-sdxl-fast": ("sdxl_lightning_t2i.json", ""),
                   "image-logo": ("sdxl_logo_t2i.json", ", LogoRedAF, logo"),
                   "image-icons": ("sdxl_icons_t2i.json", ", icredm")}


@pytest.mark.parametrize("model", list(LANES_WITH_LORA))
def test_l3_chain_order_after_the_lanes_own_lora(fake, model):
    workflow, suffix = LANES_WITH_LORA[model]
    status, body = fake.post({"model": model, "prompt": "a teapot", "seed": 5, "size": "1024x1024",
                              "loras": [{"name": "StyleB_SDXL", "strength": 0.5},
                                        {"name": "StyleA_SDXL", "strength": 0.7,
                                         "strength_clip": 0.3}]})
    assert status == 200, body
    graph = _graph_of(fake, "image")
    want = _expected_fast("a teapot", 1024, 1024, 5, workflow, suffix)
    want["1000"] = {"class_type": "LoraLoader",
                    "inputs": {"model": ["10", 0], "clip": ["10", 1],
                               "lora_name": "StyleB_SDXL.safetensors",
                               "strength_model": 0.5, "strength_clip": 0.5}}
    want["1001"] = {"class_type": "LoraLoader",
                    "inputs": {"model": ["1000", 0], "clip": ["1000", 1],
                               "lora_name": "StyleA_SDXL.safetensors",
                               "strength_model": 0.7, "strength_clip": 0.3}}
    want["5"]["inputs"]["model"] = ["1001", 0]
    want["2"]["inputs"]["clip"] = want["3"]["inputs"]["clip"] = ["1001", 1]
    assert graph == want
    assert graph["10"] == load_workflow(workflow)["10"], "the lane's own LoRA changed"
    assert graph["2"]["inputs"]["text"] == "a teapot" + suffix
    assert [i["name"] for i in body["data"][0]["loras_applied"]] == ["StyleB_SDXL", "StyleA_SDXL"]


def test_l3_clip_set_last_layer_lane_gets_the_chain_before_that_node(probe_root, loras_dir):
    """A lane laid out with a CLIPSetLastLayer "8" between its own LoRA and the encoders - in a
    scratch workflows folder, registered through MODELS at run time."""
    wf_dir = probe_root / "wf-clipset"
    shutil.copytree(WORKFLOWS_DIR, wf_dir)
    g = load_workflow("sdxl_lightning_t2i.json")
    g["8"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["10", 1],
                                                           "stop_at_clip_layer": -2}}
    g["2"]["inputs"]["clip"] = g["3"]["inputs"]["clip"] = ["8", 0]
    (wf_dir / "sdxl_clipset_probe_t2i.json").write_text(json.dumps(g, indent=1))
    w = _start_worker(ADAPTER_DIR, probe_root / "clipset", loras_dir, workflows_dir=wf_dir)
    try:
        models = w.request("get", name="MODELS")["result"]
        models["image-clipset-probe"] = {"workflow": "sdxl_clipset_probe_t2i.json",
                                         "prompt_node": "2", "latent_node": "4",
                                         "sampler_node": "5", "description": "probe lane"}
        w.request("set", values={"MODELS": models})
        status, body, _ = w.http("POST", GEN, {"model": "image-clipset-probe", "prompt": "a kite",
                                               "seed": 2, "loras": [{"name": "StyleA_SDXL",
                                                                     "strength": 0.9}]})
        assert status == 200, body
        (graph,) = [s["graph"] for s in w.request("fake_state")["submissions"]]
        assert graph["1000"]["inputs"]["clip"] == ["10", 1]
        assert graph["1000"]["inputs"]["model"] == ["10", 0], "chain not after the lane's LoRA"
        assert graph["8"]["inputs"]["clip"] == ["1000", 1], "chain not before CLIPSetLastLayer"
        assert graph["8"]["inputs"]["stop_at_clip_layer"] == -2
        assert graph["2"]["inputs"]["clip"] == graph["3"]["inputs"]["clip"] == ["8", 0]
        assert graph["5"]["inputs"]["model"] == ["1000", 0]
        _, listing, _ = w.http("GET", "/v1/models")
        row = {m["id"]: m for m in listing["data"]}["image-clipset-probe"]
        assert row["loras"]["family"] == "sdxl", "family not derived from the graph"
    finally:
        w.close()


def _walk(graph, nid, key):
    """Node ids along input `key` from `nid` back to a node without it."""
    seen, ref = [], graph[nid]["inputs"].get(key)
    while isinstance(ref, list):
        seen.append(ref[0])
        ref = graph[ref[0]]["inputs"].get(key)
    return seen


def test_l3_every_sdxl_image_id_routes_both_chains_through_the_request_lora(fake):
    """Generic over MODELS, so a lane added later is covered the moment it is merged,
    with no edit here."""
    models = fake.w.request("get", name="MODELS")["result"]
    checked = []
    for model, spec in models.items():
        if spec.get("kind") == "video" or fake.w.call("_lora_lane", model)[0] != "sdxl":
            continue
        fake.reset()
        status, body = fake.post({"model": model, "prompt": "a boat", "seed": 1,
                                  "loras": [{"name": "StyleC_SDXL", "strength": 0.4}]})
        assert status == 200, f"{model}: {body}"
        graph = fake.subs()[0]["graph"]
        req = [nid for nid, n in _loras_in(graph).items()
               if n["inputs"]["lora_name"] == "StyleC_SDXL.safetensors"]
        assert len(req) == 1, f"{model}: {len(req)} request LoRA nodes"
        assert req[0] in _walk(graph, spec["sampler_node"], "model"), f"{model}: model chain"
        for nid, n in graph.items():
            if n["class_type"] == "CLIPTextEncode":
                assert req[0] in _walk(graph, nid, "clip"), f"{model}: encoder {nid} skips the LoRA"
        checked.append(model)
    assert {"image-sdxl-fast", "image-logo", "image-icons"} <= set(checked), checked


# ---------------------------------------------------------------- L4: video (5B) is model-only

@pytest.mark.parametrize("path", [GEN, VIDEOS])
def test_l4_video_5b_is_model_only(fake, path):
    status, body = fake.post({"model": "video", "prompt": "a kite", "seed": 4, "frames": 9,
                              "loras": [{"name": "Tiny5B", "strength": 0.6}]}, path)
    assert status in (200, 202), body
    graph = _graph_of(fake, "video")
    assert graph["1000"] == {"class_type": "LoraLoaderModelOnly",
                             "inputs": {"model": ["1", 0], "lora_name": "Tiny5B.safetensors",
                                        "strength_model": 0.6}}
    assert graph["4"]["inputs"]["model"] == ["1000", 0], "not before ModelSamplingSD3"
    assert graph["8"]["inputs"]["model"] == ["4", 0]


# ---------------------------------------------------------------- L5: the refusal table

FIVE = [{"name": s, "strength": 0.5} for s in
        ("StyleA_SDXL", "StyleB_SDXL", "StyleC_SDXL", "StyleD_SDXL", "StyleE_SDXL")]

# case -> (model, extra body fields, status, code, a word the detail must contain or None)
REFUSALS = {
    "fast-not-a-list": ("image-sdxl-fast", {"loras": "StyleA_SDXL"}, 400, "loras_invalid", "list"),
    "fast-dict": ("image-sdxl-fast", {"loras": {"name": "StyleA_SDXL"}}, 400, "loras_invalid",
                  "list"),
    "fast-entry-not-object": ("image-sdxl-fast", {"loras": ["StyleA_SDXL"]}, 400, "loras_invalid",
                              "object"),
    "fast-too-many": ("image-sdxl-fast", {"loras": FIVE}, 400, "loras_invalid", "at most 4"),
    "fast-twice": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL"},
                                                 {"name": "stylea_sdxl.safetensors"}]},
                   400, "loras_invalid", "twice"),
    "fast-strength-word": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL",
                                                          "strength": "strong"}]},
                           400, "loras_invalid", "number"),
    "fast-strength-bool": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL",
                                                          "strength": True}]},
                           400, "loras_invalid", "number"),
    "fast-strength-list": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL",
                                                          "strength": [1]}]},
                           400, "loras_invalid", "number"),
    "fast-strength-clip-word": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL",
                                                               "strength_clip": "x"}]},
                                400, "loras_invalid", "strength_clip"),
    "fast-pair-field": ("image-sdxl-fast", {"loras": [{"high": "StyleA_SDXL"}]}, 400,
                        "loras_invalid", "two-stage Wan pair field"),
    "fast-strength-low": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL",
                                                         "strength_low": 1}]},
                          400, "loras_invalid", "two-stage Wan pair field"),
    "fast-unknown-key": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL", "weight": 1}]},
                         400, "loras_invalid", "unknown key"),
    "fast-no-name": ("image-sdxl-fast", {"loras": [{"strength": 1}]}, 400, "loras_invalid",
                     "name"),
    "name-dotdot": ("image-sdxl-fast", {"loras": [{"name": "../StyleA_SDXL"}]}, 400,
                    "lora_name_invalid", None),
    "name-slash": ("image-sdxl-fast", {"loras": [{"name": "sub/StyleA_SDXL"}]}, 400,
                   "lora_name_invalid", None),
    "name-backslash": ("image-sdxl-fast", {"loras": [{"name": "sub\\StyleA_SDXL"}]}, 400,
                       "lora_name_invalid", None),
    "name-drive": ("image-sdxl-fast", {"loras": [{"name": "C:StyleA_SDXL"}]}, 400,
                   "lora_name_invalid", None),
    "name-control": ("image-sdxl-fast", {"loras": [{"name": "Style\x01A"}]}, 400,
                     "lora_name_invalid", None),
    "name-empty": ("image-sdxl-fast", {"loras": [{"name": ""}]}, 400, "loras_invalid",
                   "non-empty"),
    "fast-not-found": ("image-sdxl-fast", {"loras": [{"name": "NoSuchLora"}]}, 422,
                       "lora_not_found", "NoSuchLora"),
    "fast-unknown-header": ("image-sdxl-fast", {"loras": [{"name": "Mystery"}]}, 422,
                            "lora_base_unknown", None),
    "fast-in-graph": ("image-sdxl-fast", {"loras": [{"name": "sdxl_lightning_8step_lora"}]},
                      422, "lora_already_in_graph", "sdxl_lightning_8step_lora"),
    "logo-in-graph": ("image-logo", {"loras": [{"name": "LogoRedmondV2-Logo-LogoRedmAF"}]},
                      422, "lora_already_in_graph", None),
    "icons-in-graph": ("image-icons", {"loras": [{"name": "iconsredmond"}]},
                       422, "lora_already_in_graph", None),
    "fast-strength-high": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL",
                                                          "strength": 1.6}]},
                           422, "strength_out_of_range", "1.6"),
    "fast-strength-negative": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL",
                                                              "strength": -0.1}]},
                               422, "strength_out_of_range", None),
    "fast-strength-clip-high": ("image-sdxl-fast", {"loras": [{"name": "StyleA_SDXL",
                                                               "strength_clip": 2}]},
                                422, "strength_out_of_range", "strength_clip"),
    # `image` = Qwen-Image-2.1 (model-only; strength_clip is a 400)
    "image-sdxl-file": ("image", {"loras": [{"name": "StyleA_SDXL"}]}, 422, "lora_base_mismatch",
                        "qwen-image-2.1"),
    "image-not-found": ("image", {"loras": [{"name": "NoSuchLora"}]}, 422, "lora_not_found",
                        None),
    "image-strength-clip": ("image", {"loras": [{"name": "StyleA_SDXL",
                                                 "strength_clip": 0.5}]},
                            400, "loras_invalid", "strength_clip is not valid on image"),
    # video (5B) (both endpoints)
    "video-strength-clip": ("video", {"loras": [{"name": "Tiny5B", "strength_clip": 1}]}, 400,
                            "loras_invalid", "strength_clip"),
    "video-pair-field": ("video", {"loras": [{"high": "Tiny5B"}]}, 400, "loras_invalid",
                         "two-stage Wan pair field"),
    "video-too-many": ("video", {"loras": [{"name": "Tiny5B"}, {"name": "Tiny5B"},
                                           {"name": "Tiny5B"}, {"name": "Tiny5B"}]},
                       400, "loras_invalid", "at most 3"),
    "video-twice": ("video", {"loras": [{"name": "Tiny5B"}, {"name": "tiny5b.safetensors"}]},
                    400, "loras_invalid", "twice"),
    "video-not-found": ("video", {"loras": [{"name": "NoSuchLora"}]}, 422, "lora_not_found",
                        None),
    "video-sdxl-file": ("video", {"loras": [{"name": "StyleA_SDXL"}]}, 422, "lora_base_mismatch",
                        "wan22-5b"),
}
REFUSAL_PARAMS = [(case, path) for case, (model, *_rest) in REFUSALS.items()
                  for path in ([GEN, VIDEOS] if model == "video" else [GEN])]


@pytest.mark.parametrize("case,path", REFUSAL_PARAMS, ids=[f"{c}-{'async' if p == VIDEOS else 'blocking'}"
                                                         for c, p in REFUSAL_PARAMS])
def test_l5_refusals(fake, case, path):
    model, extra, want, code, word = REFUSALS[case]
    _, before, _ = fake.w.http("GET", VIDEOS)
    body = {"model": model, "prompt": "a lighthouse", "seed": 1, **extra}
    if model == "video":
        body["frames"] = 9
    status, ans = fake.post(body, path)
    assert status == want, f"{case}: {status} {ans}"
    detail = ans["detail"]
    assert isinstance(detail, str) and detail.startswith(f"{code}: "), detail
    if word:
        assert word in detail, f"{case}: {word!r} not in {detail!r}"
    st = fake.state()
    assert not st["submissions"] and not st["events"], f"{case}: ComfyUI was reached {st['events']}"
    assert fake.files() == [], f"{case}: files written {fake.files()}"
    _, after, _ = fake.w.http("GET", VIDEOS)
    assert len(after["data"]) == len(before["data"]), f"{case}: a job record was made"
    log = fake.w.request("log")["lines"]
    assert any(f"fail {want}: {code}:" in ln for ln in log), f"{case}: no log line: {log}"


def test_l5_every_table_code_is_covered():
    codes = {c for _, _, _, c, _ in REFUSALS.values()}
    assert codes == {"loras_invalid", "lora_name_invalid", "lora_not_found", "lora_base_mismatch",
                     "lora_base_unknown", "lora_already_in_graph",
                     "strength_out_of_range"}, codes


def test_l5_valid_spaces_parens_at_plus_in_names_are_not_name_errors(fake):
    """The name syntax check refuses traversal only: a missing stem with the characters real
    stems use is a 422 lora_not_found, never a 400."""
    status, body = fake.post({"model": "image-sdxl-fast", "prompt": "x",
                              "loras": [{"name": "Some Name (v1) @x + y"}]})
    assert status == 422 and body["detail"].startswith("lora_not_found:"), body


# ---------------------------------------------------------------- L6: families

@pytest.mark.parametrize("model,entry,lora_family,lane_family", [
    ("image-sdxl-fast", {"name": "MotionA_high_noise"}, "wan22-i2v-a14b", "sdxl"),
    ("image-sdxl-fast", {"name": "Tiny5B"}, "wan22-5b", "sdxl"),
    ("video", {"name": "MotionA_low_noise"}, "wan22-i2v-a14b", "wan22-5b"),
    ("image", {"name": "Tiny5B"}, "wan22-5b", "qwen-image-2.1"),
], ids=["wan14-on-fast", "wan5-on-fast", "wan14-on-video", "wan5-on-qwen"])
def test_l6_family_mismatch_both_ways(fake, model, entry, lora_family, lane_family):
    body = {"model": model, "prompt": "x", "loras": [entry]}
    if model == "video":
        body["frames"] = 9
    status, ans = fake.post(body)
    assert status == 422 and ans["detail"].startswith("lora_base_mismatch:"), ans
    assert f"is a {lora_family} LoRA" in ans["detail"] and f"takes {lane_family}" in ans["detail"]
    assert not fake.subs()


@pytest.mark.parametrize("stem,why", [("Mystery", "no known LoRA key layout"),
                                      ("NotSafetensors", "not a safetensors"),
                                      ("OldSD15", "not SDXL")])
def test_l6_unknown_header_is_422_and_listed_unclassified(fake, stem, why):
    status, ans = fake.post({"model": "image-sdxl-fast", "prompt": "x", "loras": [{"name": stem}]})
    assert status == 422 and ans["detail"].startswith("lora_base_unknown:"), ans
    assert why in ans["detail"], ans
    _, listing, _ = fake.w.http("GET", "/v1/models")
    for row in listing["data"]:
        unc = {u["name"]: u for u in row["loras"]["unclassified"]}
        assert stem in unc and why in unc[stem]["detail"]
        assert stem not in {a["name"] for a in row["loras"]["available"]}


def test_l6_header_rule_on_every_fixture(tree):
    for stem, (_, family) in FIXTURES.items():
        path = tree.loras / f"{stem}.safetensors"
        got, detail = tree.w.call("_lora_header_family", str(path), path.stat().st_size)
        assert got == family, f"{stem}: {got} ({detail}), want {family}"


@pytest.mark.parametrize("double,single,want", [(19, 38, "chroma"), (5, 20, "flux2-klein-4b"),
                                                (8, 48, None)])
def test_l6_flux_type_headers(tree, double, single, want):
    header = {}
    for n in (0, double - 1):
        header[f"diffusion_model.double_blocks.{n}.img_attn.qkv.lora_A.weight"] = {
            "dtype": "F16", "shape": [4, 3072], "data_offsets": [0, 0]}
    for n in (0, single - 1):
        header[f"lora_unet_single_blocks_{n}_linear1.lora_down.weight"] = {
            "dtype": "F16", "shape": [4, 3072], "data_offsets": [0, 0]}
    got, detail = tree.w.call("_family_of_header", header)
    assert got == want, detail


def test_l6_family_never_comes_from_the_name(tree, tmp_path):
    """A Wan header under an SDXL-looking stem is Wan; an SDXL header under a Wan-looking stem
    is SDXL."""
    a = write_safetensors(tmp_path / "Something_SDXL_v1.safetensors", WAN14)
    b = write_safetensors(tmp_path / "Thing_high_noise.safetensors", SDXL_TE_AND_UNET)
    assert tree.w.call("_lora_header_family", str(a), a.stat().st_size)[0] == "wan22-i2v-a14b"
    assert tree.w.call("_lora_header_family", str(b), b.stat().st_size)[0] == "sdxl"


# ---------------------------------------------------------------- L7: content neutrality

def test_l7_arbitrary_stem_with_a_valid_header_loads(fake):
    stem = "My LoRA (v2) @home + any words"
    status, body = fake.post({"model": "image-sdxl-fast", "prompt": "a lamp", "seed": 1,
                              "loras": [{"name": stem, "strength": 1.0}]})
    assert status == 200, body
    hits = {n["inputs"]["lora_name"]: n for n in _loras_in(_graph_of(fake, "image")).values()}
    node = hits[f"{stem}.safetensors"]
    assert node["inputs"]["lora_name"] == f"{stem}.safetensors"
    assert body["data"][0]["loras_applied"][0]["name"] == stem


def _functions_using(tree_ast, name):
    out = set()
    for fn in ast.walk(tree_ast):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(fn)):
                out.add(fn.name)
    return out


def test_l7_no_keyword_or_stem_filter_in_the_module():
    src = (ADAPTER_DIR / "main.py").read_text(encoding="utf-8")
    mod = ast.parse(src)
    # the one stem table is an informational label, read by the listing only
    assert _functions_using(mod, "LORA_ROLE_HINTS") == {"_lora_listing"}
    # no deny/allow word lists anywhere in the module
    idents = {n.id for n in ast.walk(mod) if isinstance(n, ast.Name)} | \
             {n.name for n in ast.walk(mod) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    # the module carries no deny/allow word list of any kind
    filt = re.compile(r"(?i)(deny|allow|block|ban|forbid|filter|keyword|banned|blacklist|whitelist)"
                      r"_?(list|words|terms|stems|names|set)s?$")
    assert not [i for i in idents if filt.search(i)], [i for i in idents if filt.search(i)]
    # validation never sees the prompt
    validators = {"_validate_loras", "_lora_shape", "_lora_name", "_lora_number",
                  "_lora_resolve_stem", "_lora_strength", "_family_of_header",
                  "_lora_header_family"}
    for fn in ast.walk(mod):
        if isinstance(fn, ast.FunctionDef) and fn.name in validators:
            names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | \
                    {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
            assert "prompt" not in names, f"{fn.name} reads the prompt"
    assert validators <= {fn.name for fn in ast.walk(mod) if isinstance(fn, ast.FunctionDef)}


# ---------------------------------------------------------------- L8: /v1/models listing, cache

@pytest.fixture
def lister(probe_root, tmp_path):
    folder = make_loras_dir(tmp_path / "loras", stems={"StyleA_SDXL", "StyleB_SDXL",
                                                       "sdxl_lightning_8step_lora",
                                                       "LogoRedmondV2-Logo-LogoRedmAF",
                                                       "IconsRedmond", "MotionA_high_noise",
                                                       "MotionA_low_noise", "Mystery"})
    w = _start_worker(ADAPTER_DIR, tmp_path / "io", folder)
    yield _Probe(w, tmp_path / "io", folder)
    w.close()


def _rows(p):
    status, body, _ = p.w.http("GET", "/v1/models")
    assert status == 200, body
    return {m["id"]: m for m in body["data"]}


def _settled(p, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        rows = _rows(p)
        if all(r["loras"]["sha256_pending"] == 0 for r in rows.values()):
            return rows
        time.sleep(0.2)
    pytest.fail("sha256 never settled")


def _stats(p):
    return p.w.request("get", name="_LORA_STATS")["result"]


def test_l8_listing_blocks_bytes_sha256(lister):
    rows = _settled(lister)
    assert set(rows) == set(KEPT_IDS), rows
    for model, row in rows.items():
        b = row["loras"]
        assert set(b) >= {"family", "max", "strength_range", "fields", "available",
                          "sha256_pending", "unclassified"}, model
        assert "pairs" not in b, model
        assert b["strength_range"] == [0.0, STRENGTH_MAX]
        for a in b["available"]:
            path = lister.loras / f"{a['name']}.safetensors"
            assert a["bytes"] == path.stat().st_size and a["sha256"] == _sha(path.read_bytes())
        assert [u["name"] for u in b["unclassified"]] == ["Mystery"]
    fast = {a["name"]: a for a in rows["image-sdxl-fast"]["loras"]["available"]}
    assert rows["image-sdxl-fast"]["loras"]["family"] == "sdxl" and \
        rows["image-sdxl-fast"]["loras"]["max"] == 4
    assert fast["sdxl_lightning_8step_lora"]["in_graph"] is True
    assert fast["sdxl_lightning_8step_lora"]["role"] == "speed"
    assert fast["StyleA_SDXL"]["in_graph"] is False and fast["StyleA_SDXL"]["role"] is None
    logo = {a["name"]: a for a in rows["image-logo"]["loras"]["available"]}
    assert logo["LogoRedmondV2-Logo-LogoRedmAF"]["in_graph"] is True
    icons = {a["name"]: a for a in rows["image-icons"]["loras"]["available"]}
    assert icons["IconsRedmond"]["in_graph"] is True
    assert rows["image"]["loras"]["available"] == [] and rows["image"]["loras"]["family"] == \
        "qwen-image-2.1"
    assert rows["image"]["loras"]["fields"] == ["name", "strength"]        # model-only
    assert rows["video"]["loras"]["family"] == "wan22-5b" and rows["video"]["loras"]["max"] == 3


def test_l8_cache_add_remove_and_no_recompute(lister):
    _settled(lister)
    st0 = _stats(lister)
    assert st0["hashes_computed"] == 8 and st0["headers_read"] == 8
    for _ in range(3):
        _settled(lister)
    assert _stats(lister) == st0, "the cache recomputed with nothing changed"

    # a file added appears at the next listing, with no restart
    new = write_safetensors(lister.loras / "StyleD_SDXL.safetensors", SDXL_UNET_ONLY)
    rows = _settled(lister)
    names = [a["name"] for a in rows["image-sdxl-fast"]["loras"]["available"]]
    assert "StyleD_SDXL" in names
    assert _stats(lister)["hashes_computed"] == st0["hashes_computed"] + 1

    # and it is usable at once
    status, body = lister.post({"model": "image-sdxl-fast", "prompt": "x",
                                "loras": [{"name": "StyleD_SDXL", "strength": 0.3}]})
    assert status == 200 and body["data"][0]["loras_applied"][0]["sha256"] == _sha(new.read_bytes())
    assert _stats(lister)["hashes_computed"] == st0["hashes_computed"] + 1, "the request re-hashed"

    # a new version (size + mtime change) is re-read and re-hashed once
    write_safetensors(new, SDXL_UNET_ONLY, salt=b"v2")
    rows = _settled(lister)
    entry = {a["name"]: a for a in rows["image-sdxl-fast"]["loras"]["available"]}["StyleD_SDXL"]
    assert entry["sha256"] == _sha(new.read_bytes()) and entry["bytes"] == new.stat().st_size
    assert _stats(lister)["hashes_computed"] == st0["hashes_computed"] + 2

    # removed: gone from the listing and a 422 on request
    new.unlink()
    rows = _rows(lister)
    assert "StyleD_SDXL" not in [a["name"] for a in rows["image-sdxl-fast"]["loras"]["available"]]
    status, body = lister.post({"model": "image-sdxl-fast", "prompt": "x",
                                "loras": [{"name": "StyleD_SDXL"}]})
    assert status == 422 and body["detail"].startswith("lora_not_found:"), body


def test_l8_first_listing_does_not_wait_for_hashes(lister):
    """The listing reports sha256 null + sha256_pending for a version not hashed yet and returns;
    the background thread fills it in."""
    big = lister.loras / "Bulk_SDXL.safetensors"
    write_safetensors(big, SDXL_UNET_ONLY, salt=os.urandom(64 * 1024 * 1024))   # 64 MiB
    t0 = time.time()
    rows = _rows(lister)
    first = time.time() - t0
    entry = {a["name"]: a for a in rows["image-sdxl-fast"]["loras"]["available"]}["Bulk_SDXL"]
    settled = _settled(lister, timeout=60)
    done = {a["name"]: a for a in settled["image-sdxl-fast"]["loras"]["available"]}["Bulk_SDXL"]
    assert done["sha256"] == _sha(big.read_bytes())
    print(f"first listing {first:.2f}s, sha256 then {entry['sha256'] and 'ready' or 'pending'}")
    assert entry["sha256"] is None or first < 5.0


# ---------------------------------------------------------------- L9: the echo

def test_l9_image_items_echo(fake):
    status, body = fake.post({"model": "image-sdxl-fast", "prompt": "a quiet harbour at dawn",
                              "seed": 9, "n": 2, "size": "512x512",
                              "loras": [{"name": "StyleA_SDXL", "strength": 0.8},
                                        {"name": "StyleB_SDXL", "strength": 0.6,
                                         "strength_clip": 0.4}]})
    assert status == 200, body
    want = [{"name": "StyleA_SDXL", "strength": 0.8, "strength_clip": 0.8,
             "sha256": _file_sha(fake, "StyleA_SDXL")},
            {"name": "StyleB_SDXL", "strength": 0.6, "strength_clip": 0.4,
             "sha256": _file_sha(fake, "StyleB_SDXL")}]
    # the fake ComfyUI writes one file per batch; every item the adapter returns carries the echo
    assert body["data"] and all(i["loras_applied"] == want for i in body["data"])
    assert _graph_of(fake, "image")["4"]["inputs"]["batch_size"] == 2
    log = fake.w.request("log")["lines"]
    for item in want:
        assert any(f"lora applied on image-sdxl-fast (loras): {item['name']} sha256 {item['sha256']}"
                   for ln in log), log
    assert not any("harbour" in ln for ln in log), "the prompt reached the log"


def test_l9_no_loras_echoes_empty_everywhere(fake):
    status, body = fake.post({"model": "image-sdxl-fast", "prompt": "x", "seed": 1})
    assert status == 200 and body["data"][0]["loras_applied"] == []
    status, body = fake.post({"model": "video", "prompt": "x", "seed": 1, "frames": 9})
    assert status == 200 and body["data"][0]["loras_applied"] == []
    status, job = fake.post({"model": "video", "prompt": "x", "seed": 1, "frames": 9}, VIDEOS)
    assert status == 202 and job["loras_applied"] == []


@pytest.mark.parametrize("model", ["video"])
def test_l9_async_record_echo(fake, model):
    body = {"model": model, "prompt": "a lighthouse", "seed": 2, "frames": 9,
            "loras": [{"name": "Tiny5B", "strength": 0.5}]}
    status, job = fake.post(body, VIDEOS)
    assert status == 202, job
    done = _await_job(fake, job["id"])
    assert done["status"] == "completed", done
    want = [{"name": "Tiny5B", "strength": 0.5, "sha256": _file_sha(fake, "Tiny5B")}]
    for rec in (job, done):
        assert rec["loras_applied"] == want and "start_frame_loras_applied" not in rec
    _, listed, _ = fake.w.http("GET", VIDEOS)
    rec = {j["id"]: j for j in listed["data"]}[job["id"]]
    assert rec["loras_applied"] == want


# ---------------------------------------------------------------- GPU rows (run later)

LORA_PNG_DIR = os.environ.get("LORA_PNG_DIR", str(REPO_ROOT / "measure-adapter" / "loras"))
# the free-RAM floor a G row must keep (the box's own red line for a render)
RAM_FLOOR_GB = 1.0
VRAM_CEILING_GB = 24.0


def _gpu():
    import test_25_video_adapter as t25
    return t25


def _real_sha(stem):
    h = hashlib.sha256()
    with open(COMFY_DIR / "models" / "loras" / f"{stem}.safetensors", "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _record(key, value):
    from conftest import record_measurement
    record_measurement(key, value)


def _record_extremes(row, min_ram, max_vram):
    """Fold one row's trough / peak into the running extremes over every G row."""
    from conftest import MEASUREMENTS_FILE, record_measurement
    data = json.loads(MEASUREMENTS_FILE.read_text()) if MEASUREMENTS_FILE.exists() else {}
    old_ram = data.get("free_system_ram_min_during_loras_gb")
    old_vram = data.get("vram_used_max_during_loras_gb")
    if min_ram is not None and (old_ram is None or min_ram < old_ram):
        record_measurement("free_system_ram_min_during_loras_gb", round(min_ram, 2))
        record_measurement("free_system_ram_min_during_loras_row", row)
    if max_vram is not None and (old_vram is None or max_vram > old_vram):
        record_measurement("vram_used_max_during_loras_gb", round(max_vram, 2))
        record_measurement("vram_used_max_during_loras_row", row)


def _sampled(t25, payload, timeout=900):
    sampler = t25.MemorySampler()
    sampler.start()
    try:
        resp, seconds = t25.post_generation(payload, timeout=timeout)
    finally:
        min_ram, max_vram = sampler.stop()
    return resp, seconds, min_ram, max_vram


def _listed(model):
    rows = {m["id"]: m for m in http_json(f"{ADAPTER_URL}/v1/models", timeout=60)["data"]}
    return rows[model]["loras"]


def _pick_loras(model, n):
    """The first n usable loras for the lane (hashed, not the lane's own graph file), by name."""
    cands = [a["name"] for a in _listed(model)["available"]
             if a.get("sha256") and not a.get("in_graph")]
    assert len(cands) >= n, f"{model}: only {len(cands)} usable loras in the real folder"
    return cands[:n]


@pytest.mark.gpu
def test_g1_image_sdxl_fast_one_lora_renders_differs_and_reproduces(adapter):
    """G1: image-sdxl-fast + one style LoRA 0.8 renders; the same seed + loras gives the same
    image; the same seed with no loras gives a different one (the LoRA reached the sampler)."""
    t25 = _gpu()
    t25.wait_for_idle()
    (stem,) = _pick_loras("image-sdxl-fast", 1)
    plain = {"model": "image-sdxl-fast", "prompt": "a red fox sitting on a mossy stone",
             "seed": 20261002, "size": "1024x1024"}
    payload = dict(plain, loras=[{"name": stem, "strength": 0.8}])
    first, seconds, min_ram, max_vram = _sampled(t25, payload)
    # ComfyUI caches an identical graph: the repeat answers in ~1 s with no render, so this
    # proves the adapter builds the SAME graph for the same request (any drift would render)
    second, seconds_2 = t25.post_generation(payload, timeout=900)
    base, seconds_plain = t25.post_generation(plain, timeout=900)
    a = base64.b64decode(first["data"][0]["b64_json"])
    b = base64.b64decode(second["data"][0]["b64_json"])
    c = base64.b64decode(base["data"][0]["b64_json"])
    os.makedirs(LORA_PNG_DIR, exist_ok=True)
    with open(os.path.join(LORA_PNG_DIR, f"g1-image-sdxl-fast-{stem}-0.8.png"), "wb") as fh:
        fh.write(a)
    with open(os.path.join(LORA_PNG_DIR, "g1-image-sdxl-fast-no-lora.png"), "wb") as fh:
        fh.write(c)
    assert a[:8] == PNG_MAGIC and c[:8] == PNG_MAGIC
    assert _sha(a) == _sha(b), "same seed + loras gave another image"
    assert _sha(a) != _sha(c), "the LoRA did not change the render at the same seed"
    echo = first["data"][0]["loras_applied"]
    assert echo == [{"name": stem, "strength": 0.8, "strength_clip": 0.8,
                     "sha256": _real_sha(stem)}], echo
    assert base["data"][0]["loras_applied"] == []
    _record("adapter_lora_g1", {"seconds": round(seconds, 1), "seconds_repeat": round(seconds_2, 1),
                                "seconds_no_lora": round(seconds_plain, 1),
                                "vram_peak_gb": round(max_vram, 2),
                                "free_ram_min_gb": round(min_ram, 2), "loras_applied": echo})
    _record_extremes("g1", min_ram, max_vram)
    assert max_vram <= VRAM_CEILING_GB and min_ram >= RAM_FLOOR_GB, (max_vram, min_ram)


@pytest.mark.gpu
def test_g2_image_sdxl_fast_max_loras(adapter):
    """G2: the image max (LORA_MAX_IMAGE = 4) on image-sdxl-fast - memory and seconds; the
    constant comes down to what passed if this fails."""
    t25 = _gpu()
    t25.wait_for_idle()
    loras = [{"name": s, "strength": 0.6} for s in _pick_loras("image-sdxl-fast", 4)]
    assert _listed("image-sdxl-fast")["max"] == len(loras), "the row no longer probes the max"
    resp, seconds, min_ram, max_vram = _sampled(
        t25, {"model": "image-sdxl-fast", "prompt": "a city street at night", "seed": 7,
              "loras": loras})
    assert base64.b64decode(resp["data"][0]["b64_json"])[:8] == PNG_MAGIC
    assert [e["name"] for e in resp["data"][0]["loras_applied"]] == [e["name"] for e in loras]
    _record("adapter_lora_g2", {"seconds": round(seconds, 1), "vram_peak_gb": round(max_vram, 2),
                                "free_ram_min_gb": round(min_ram, 2)})
    _record_extremes("g2", min_ram, max_vram)
    assert max_vram <= VRAM_CEILING_GB and min_ram >= RAM_FLOOR_GB, (max_vram, min_ram)


@pytest.mark.gpu
def test_g3_video_5b_one_lora(adapter):
    """G3: `video` 640x384 + one Wan 2.2 5B LoRA 0.8: an MP4 inside the lane's deadline, the
    echo names the file with its sha256; clip seconds (LoRA load included), VRAM peak, free-RAM
    floor."""
    t25 = _gpu()
    t25.wait_for_idle()
    (stem,) = _pick_loras("video", 1)
    resp, seconds, min_ram, max_vram = _sampled(
        t25, {"model": "video", "seed": 11, "prompt": "a candle flame on a windowsill, steady camera",
              "loras": [{"name": stem, "strength": 0.8}]})
    item = resp["data"][0]
    assert t25.mp4_bytes(item)[4:8] == b"ftyp"
    echo = item["loras_applied"]
    assert echo == [{"name": stem, "strength": 0.8, "sha256": _real_sha(stem)}], echo
    _record("adapter_lora_g3", {"seconds": round(seconds, 1),
                                "render_seconds": item["render_seconds"],
                                "vram_peak_gb": round(max_vram, 2),
                                "free_ram_min_gb": round(min_ram, 2), "loras_applied": echo})
    _record_extremes("g3", min_ram, max_vram)
    assert seconds < 600 and min_ram >= RAM_FLOOR_GB, (seconds, min_ram)

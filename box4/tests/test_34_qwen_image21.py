import base64
import json
from pathlib import Path

import pytest

from adapter_probe import PNG_MAGIC
from conftest import REPO_ROOT, WORKFLOWS_DIR, load_workflow
from test_27_loras import (ADAPTER_DIR, GEN, REF_RE, _Probe, _start_worker, make_loras_dir,
                           write_safetensors)

NOCTQ_NEGATIVE = ("artifacts, gpt-image, washed-out colors, low quality, low resolution, AI slop, "
                  "deviantart, sloppy lines, rough sketch, blurry, indistinct, missing fingers, "
                  "badly drawn hands, wrong number of fingers")
T2I, REF = "qwen_image21_t2i.json", "qwen_image21_reference.json"
STAGED_LORA = REPO_ROOT / "staging" / "qwen-image-2.1" / "lora" / "staged_lora.safetensors"
REF_PNG = PNG_MAGIC + b"a reference render for the lane switch rows"


def _qwen21(blocks=32, width=4096, style="peft", parts=("attn.to_q", "attn.to_k", "attn.to_v",
                                                        "attn.to_out.0", "img_mlp.gate_up",
                                                        "img_mlp.out")):
    out = {}
    for n in (0, blocks - 1):
        for part in parts:
            inw = 12288 if part == "img_mlp.out" else width
            outw = 24576 if part == "img_mlp.gate_up" else width
            if style == "peft":
                out[f"diffusion_model.transformer_blocks.{n}.{part}.lora_A.weight"] = [2, inw]
                out[f"diffusion_model.transformer_blocks.{n}.{part}.lora_B.weight"] = [outw, 2]
            else:                                   # kohya: lora_unet_transformer_blocks_N_*
                base = f"lora_unet_transformer_blocks_{n}_{part.replace('.', '_')}"
                out[f"{base}.lora_down.weight"] = [2, inw]
                out[f"{base}.lora_up.weight"] = [outw, 2]
    return out


def _qwen_image_1():
    """Qwen-Image (v1, 20B): double-stream, 60 blocks, 3072 wide, txt_mlp / add_q_proj."""
    out = {}
    for n in (0, 59):
        for part in ("attn.to_q", "attn.add_q_proj", "img_mlp.net.0.proj", "txt_mlp.net.0.proj"):
            out[f"diffusion_model.transformer_blocks.{n}.{part}.lora_A.weight"] = [2, 3072]
            out[f"diffusion_model.transformer_blocks.{n}.{part}.lora_B.weight"] = [3072, 2]
    return out


def _klein_diffusers():
    """FLUX.2 klein 4B in diffusers names: 5 double transformer_blocks + 20 single, 3072 wide."""
    out = {}
    for n in (0, 4):
        out[f"transformer.transformer_blocks.{n}.attn.to_q.lora_A.weight"] = [2, 3072]
        out[f"transformer.transformer_blocks.{n}.attn.add_q_proj.lora_A.weight"] = [2, 3072]
    for n in (0, 19):
        out[f"transformer.single_transformer_blocks.{n}.attn.to_q.lora_A.weight"] = [2, 3072]
    return out


def _flux_bfl(double, single):
    out = {}
    for n in (0, double - 1):
        out[f"diffusion_model.double_blocks.{n}.img_attn.qkv.lora_A.weight"] = [2, 64]
    for n in (0, single - 1):
        out[f"diffusion_model.single_blocks.{n}.linear1.lora_A.weight"] = [2, 64]
    return out


# ---------------------------------------------------------------- harness

@pytest.fixture(scope="module")
def probe_root(tmp_path_factory):
    return tmp_path_factory.mktemp("qwen21-probe")


@pytest.fixture(scope="module")
def loras_dir(probe_root):
    folder = make_loras_dir(probe_root / "loras")
    write_safetensors(folder / "QwenStyle.safetensors", _qwen21(), {"ss_base_model_version": "qwen_image_2"})
    write_safetensors(folder / "QwenAttnOnly.safetensors",
                      _qwen21(parts=("attn.to_q", "attn.to_k", "attn.to_v")))
    write_safetensors(folder / "KleinStyle.safetensors", _flux_bfl(5, 20))
    return folder


@pytest.fixture(scope="module")
def tree(probe_root, loras_dir):
    w = _start_worker(ADAPTER_DIR, probe_root / "tree", loras_dir)
    yield _Probe(w, probe_root / "tree", loras_dir)
    w.close()


def _post(tree, body):
    tree.reset()
    status, js = tree.post(body)
    return status, js, tree.subs()


# ---------------------------------------------------------------- Q0: lane row + workflow files

def test_q0_lane_row(tree):
    spec = tree.w.request("get", name="MODELS")["result"]["image"]
    assert spec["workflow"] == T2I and spec["reference_workflow"] == REF
    assert (spec["prompt_node"], spec["latent_node"], spec["sampler_node"], spec["reference_node"]) == \
        ("4", "6", "7", "10")
    assert spec["lora_model_only"] is True and spec["size_multiple"] == 32
    assert spec["description"] == "Qwen-Image-2.1 default image model"
    assert "reference_mode" not in spec and "negative_suffix" not in spec


def test_q0_t2i_workflow_file():
    raw = (WORKFLOWS_DIR / T2I).read_bytes()
    assert raw.isascii()
    g = json.loads(raw)
    assert {k: n["class_type"] for k, n in g.items()} == {
        "1": "UNETLoader", "2": "CLIPLoader", "3": "VAELoader", "4": "TextEncodeQwenImage21",
        "5": "QwenImage21Cache", "6": "EmptyLatentImage", "7": "KSampler", "8": "VAEDecode",
        "9": "SaveImage"}
    assert g["1"]["inputs"] == {"unet_name": "qwen_image_2.1_int8_convrot.safetensors", "weight_dtype": "default"}
    assert g["2"]["inputs"] == {"clip_name": "qwen3vl_8b_int8_convrot.safetensors", "type": "qwen_image",
                                "device": "default"}
    assert g["3"]["inputs"] == {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}
    enc = g["4"]["inputs"]
    assert enc["clip"] == ["2", 0] and enc["negative_prompt"] == NOCTQ_NEGATIVE
    assert enc["resolution"] == 1024 and "text" not in enc and "vae" not in enc
    assert not [k for k in enc if k.startswith("images.")]
    assert g["5"]["inputs"] == {"model": ["1", 0], "device": "auto", "dtype": "default"}
    assert g["6"]["inputs"] == {"width": 1024, "height": 1024, "batch_size": 1}
    ks = g["7"]["inputs"]
    assert (ks["model"], ks["positive"], ks["negative"], ks["latent_image"]) == \
        (["5", 0], ["4", 0], ["4", 1], ["6", 0])
    assert (ks["steps"], ks["cfg"], ks["sampler_name"], ks["scheduler"], ks["denoise"]) == \
        (25, 3.0, "euler", "simple", 1.0)
    assert g["8"]["inputs"] == {"samples": ["7", 0], "vae": ["3", 0]}
    assert g["9"]["inputs"] == {"images": ["8", 0], "filename_prefix": "qwen_image21"}


def test_q0_reference_workflow_file():
    raw = (WORKFLOWS_DIR / REF).read_bytes()
    assert raw.isascii()
    g, t2i = json.loads(raw), load_workflow(T2I)
    assert sorted(g) == sorted(list(t2i) + ["10"])
    assert g["10"] == {"class_type": "LoadImage", "inputs": {"image": "feiwa-ref/set-by-the-adapter.png"}}
    enc, enc0 = g["4"]["inputs"], t2i["4"]["inputs"]
    assert enc["images.image_1"] == ["10", 0] and enc["vae"] == ["3", 0]
    assert {k: v for k, v in enc.items() if k not in ("images.image_1", "vae", "prompt")} == \
        {k: v for k, v in enc0.items() if k != "prompt"}
    for nid in t2i:
        if nid != "4":
            assert g[nid] == t2i[nid], f"node {nid} differs from {T2I}"


# ---------------------------------------------------------------- Q1: t2i request

def test_q1_t2i_post_writes_prompt_size_seed(tree):
    status, js, subs = _post(tree, {"model": "image", "prompt": "a lighthouse at dusk",
                                    "size": "832x1216", "seed": 42})
    assert status == 200, js
    assert len(subs) == 1
    g = subs[0]["graph"]
    want = load_workflow(T2I)
    want["4"]["inputs"]["prompt"] = "a lighthouse at dusk"
    want["6"]["inputs"].update({"width": 832, "height": 1216, "batch_size": 1})
    want["7"]["inputs"]["seed"] = 42
    assert g == want
    item = js["data"][0]
    assert item["seed"] == 42 and item["reference_used"] is False and item["loras_applied"] == []


@pytest.mark.parametrize("size,want", [("1024x1024", (1024, 1024)), ("832x1216", (832, 1216)),
                                       ("1216x832", (1216, 832)), ("1000x1000", (992, 992)),
                                       ("1016x776", (992, 768)), ("256x2048", (256, 2048))])
def test_q1_sizes_floor_to_32(tree, size, want):
    status, js, subs = _post(tree, {"model": "image", "prompt": "a lighthouse", "size": size, "seed": 1})
    assert status == 200, js
    lat = subs[0]["graph"]["6"]["inputs"]
    assert (lat["width"], lat["height"]) == want


def test_q1_batch_n(tree):
    status, js, subs = _post(tree, {"model": "image", "prompt": "a lighthouse", "n": 2, "seed": 3})
    assert status == 200, js
    assert subs[0]["graph"]["6"]["inputs"]["batch_size"] == 2


# ---------------------------------------------------------------- Q2: reference graph

def test_q2_reference_post_runs_the_reference_graph(tree):
    status, js, subs = _post(tree, {"model": "image", "prompt": "the same scene at night",
                                    "size": "1024x1024", "seed": 42,
                                    "reference_image": base64.b64encode(REF_PNG).decode()})
    assert status == 200, js
    (sub,) = subs
    g = sub["graph"]
    assert REF_RE.fullmatch(g["10"]["inputs"]["image"]) and sub["load_image_present"]
    want = load_workflow(REF)
    want["4"]["inputs"]["prompt"] = "the same scene at night"
    want["6"]["inputs"].update({"width": 1024, "height": 1024, "batch_size": 1})
    want["7"]["inputs"]["seed"] = 42
    want["10"]["inputs"]["image"] = g["10"]["inputs"]["image"]
    assert g == want
    item = js["data"][0]
    assert item["reference_used"] is True and item["reference_strength"] is None
    assert tree.wait_no_files() == [], "the uploaded reference outlived the request"


def test_q2_reference_strength_ignored_on_image(tree):
    status, js, subs = _post(tree, {"model": "image", "prompt": "night", "seed": 5,
                                    "reference_image": base64.b64encode(REF_PNG).decode(),
                                    "reference_strength": 0.5})
    assert status == 200, js
    assert js["data"][0]["reference_strength"] is None
    assert subs[0]["graph"]["7"]["inputs"]["denoise"] == 1.0


# ---------------------------------------------------------------- Q3: LoRA family from the header

@pytest.mark.parametrize("tensors,want", [
    (_qwen21(), "qwen-image-2.1"),
    (_qwen21(parts=("attn.to_q", "attn.to_k", "attn.to_v")), "qwen-image-2.1"),
    (_qwen21(parts=("img_mlp.gate_up", "img_mlp.out")), "qwen-image-2.1"),
    (_qwen21(style="kohya"), "qwen-image-2.1"),
    (_qwen21(blocks=16), "qwen-image-2.1"),
    (_qwen21(blocks=60), None),                      # wider than the 32-layer DiT
    (_qwen21(width=3072), None),                     # not 4096 wide -> the FLUX-type rule, no match
    (_qwen_image_1(), None),
    (_klein_diffusers(), "flux2-klein-4b"),
    (_flux_bfl(5, 20), "flux2-klein-4b"),
    (_flux_bfl(19, 38), "chroma"),
])
def test_q3_family_of_header(tree, tensors, want):
    header = {k: {"dtype": "F16", "shape": v, "data_offsets": [0, 0]} for k, v in tensors.items()}
    got, detail = tree.w.call("_family_of_header", header)
    assert got == want, detail


def test_q3_real_staged_lora_file(tree):
    if not STAGED_LORA.exists():
        pytest.skip(f"{STAGED_LORA} not on this box")
    got, detail = tree.w.call("_lora_header_family", str(STAGED_LORA), STAGED_LORA.stat().st_size)
    assert got == "qwen-image-2.1", detail
    assert "32 blocks" in detail


def test_q3_graph_family_and_lane(tree):
    assert tree.w.call("_lora_lane", "image") == ["qwen-image-2.1", "single", 4]
    assert tree.w.call("_graph_family", load_workflow(T2I)) == "qwen-image-2.1"


# ---------------------------------------------------------------- Q4: loras on `image`

@pytest.mark.parametrize("with_ref", [False, True])
def test_q4_qwen_lora_is_model_only_before_the_cache(tree, with_ref):
    body = {"model": "image", "prompt": "a lighthouse", "size": "1024x1024", "seed": 9,
            "loras": [{"name": "QwenStyle", "strength": 0.8}]}
    if with_ref:
        body["reference_image"] = base64.b64encode(REF_PNG).decode()
    status, js, subs = _post(tree, body)
    assert status == 200, js
    g = subs[0]["graph"]
    loras = {k: n for k, n in g.items() if "Lora" in n["class_type"]}
    assert list(loras) == ["1000"]
    assert loras["1000"] == {"class_type": "LoraLoaderModelOnly",
                             "inputs": {"model": ["1", 0], "lora_name": "QwenStyle.safetensors",
                                        "strength_model": 0.8}}
    assert g["5"]["inputs"]["model"] == ["1000", 0]          # the cache takes the LoRA'd model
    assert g["7"]["inputs"]["model"] == ["5", 0]
    assert g["4"]["inputs"]["clip"] == ["2", 0]              # no CLIP LoRA path
    (applied,) = js["data"][0]["loras_applied"]
    assert applied["name"] == "QwenStyle" and applied["strength"] == 0.8
    assert "strength_clip" not in applied and len(applied["sha256"]) == 64


def test_q4_two_qwen_loras_chain_in_request_order(tree):
    status, js, subs = _post(tree, {"model": "image", "prompt": "a lighthouse", "seed": 9,
                                    "loras": [{"name": "QwenStyle", "strength": 0.6},
                                              {"name": "QwenAttnOnly", "strength": 0.4}]})
    assert status == 200, js
    g = subs[0]["graph"]
    assert g["1000"]["inputs"]["model"] == ["1", 0] and g["1000"]["inputs"]["lora_name"] == "QwenStyle.safetensors"
    assert g["1001"]["inputs"]["model"] == ["1000", 0]
    assert g["5"]["inputs"]["model"] == ["1001", 0]


@pytest.mark.parametrize("lora,status,code,needle", [
    ({"name": "StyleA_SDXL", "strength": 0.8}, 422, "lora_base_mismatch", "qwen-image-2.1"),
    ({"name": "KleinStyle", "strength": 0.8}, 422, "lora_base_mismatch", "flux2-klein-4b"),
    ({"name": "MotionA_high_noise"}, 422, "lora_base_mismatch", "wan22-i2v-a14b"),
    ({"name": "QwenStyle", "strength": 0.8, "strength_clip": 0.5}, 400, "loras_invalid",
     "strength_clip is not valid on image"),
    ({"name": "QwenStyle", "high": "x"}, 400, "loras_invalid", "two-stage Wan pair field"),
    ({"name": "NoSuchLora"}, 422, "lora_not_found", "NoSuchLora"),
])
def test_q4_refusals_queue_nothing(tree, lora, status, code, needle):
    got, js, subs = _post(tree, {"model": "image", "prompt": "a lighthouse", "loras": [lora]})
    assert got == status, js
    assert js["detail"].startswith(code + ":") and needle in js["detail"], js["detail"]
    assert subs == []


def test_q4_models_row_lists_the_qwen_family(tree):
    status, js, _ = tree.w.http("GET", "/v1/models")
    assert status == 200
    row = {r["id"]: r for r in js["data"]}["image"]
    assert row["description"] == "Qwen-Image-2.1 default image model"
    block = row["loras"]
    assert block["family"] == "qwen-image-2.1" and block["max"] == 4
    assert block["fields"] == ["name", "strength"]
    assert [a["name"] for a in block["available"]] == ["QwenAttnOnly", "QwenStyle"]
    assert "reference_image" not in row and "negative_prompt" not in row

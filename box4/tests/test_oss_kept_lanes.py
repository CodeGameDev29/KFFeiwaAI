"""The open-source export's contract row: this adapter serves exactly the five general lanes.

One ProbeWorker (tests/adapter_probe.py) runs box4/adapter/main.py in-process under its own
interpreter, behind the fake ComfyUI - no port, no GPU, no ComfyUI:
  (a) GET /v1/models lists exactly image, image-sdxl-fast, image-logo, image-icons, video
  (b) a removed id gets the adapter's existing unknown-model error, on both endpoints
"""
import pytest

from adapter_probe import ProbeWorker
from conftest import BOX4_DIR, COMFY_PYTHON

ADAPTER_DIR = BOX4_DIR / "adapter"
KEPT = ["image", "image-sdxl-fast", "image-logo", "image-icons", "video"]


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("kept-lanes")
    loras = root / "loras"
    loras.mkdir()
    (loras / "put_loras_here").write_bytes(b"")
    (root / "input").mkdir()
    (root / "temp").mkdir()
    w = ProbeWorker(COMFY_PYTHON, ADAPTER_DIR, fake_comfy=True,
                    env={"COMFY_INPUT_DIR": str(root / "input"),
                         "COMFY_TEMP_DIR": str(root / "temp"),
                         "LORAS_DIR": str(loras)})
    yield w
    w.close()


def test_models_lists_exactly_the_five_kept_ids(tree):
    status, body, _ = tree.http("GET", "/v1/models")
    assert status == 200, body
    assert [m["id"] for m in body["data"]] == KEPT


@pytest.mark.parametrize("model", ["image-sdxl", "image-chroma", "image-anime", "image-cartoon"])
def test_removed_ids_get_the_unknown_model_error(tree, model):
    status, body, _ = tree.http("POST", "/v1/images/generations", {"model": model, "prompt": "x"})
    assert status == 404, body
    assert "unknown model" in str(body)


def test_an_unknown_video_id_gets_the_video_unknown_model_error(tree):
    # any id the adapter does not serve
    removed = "video-unknown-lane"
    status, body, _ = tree.http("POST", "/v1/videos", {"model": removed, "prompt": "x"})
    assert status == 404, body
    assert "unknown video model" in str(body)

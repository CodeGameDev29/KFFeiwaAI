"""Two images of different sizes in one request (box3/adapter/engine.py, "two images of different sizes").


Nothing here loads weights or touches a service: the model is the real upstream `Model` class with its vision
tower replaced by a stub whose "features" are the arrays the test hands it, so the patched `extract_feature` and
upstream's own `_merge_features` run for real on (1, N_i, 2688) inputs.
"""
import importlib
import inspect
import sys
from pathlib import Path

import pytest

pytest.importorskip("mlx_vlm")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
box3_engine = importlib.import_module("engine")  # importing it installs Box 3's patches, as the daemons run it

model_mod = importlib.import_module("mlx_vlm.models.nemotron_h_nano_omni.nemotron_h_nano_omni")

D = 2688   # text hidden size of Nemotron-3-Nano-Omni-30B: the features' last axis in the engine.log failures


class _StubModel(model_mod.Model):
    """The real Model class; `_extract_feature_single` returns its input (a fake feature array) unchanged."""

    def __init__(self, img_context_token_id=7):
        nn.Module.__init__(self)
        self.img_context_token_id = img_context_token_id

    def _extract_feature_single(self, pixel_values):
        return pixel_values


def _feat(n, seed):
    return mx.random.normal((1, n, D), key=mx.random.key(seed))


def test_the_patch_is_installed_on_the_pinned_mlx_vlm():
    assert box3_engine.IMAGE_FEATURE_JOIN == "ON", box3_engine.IMAGE_FEATURE_JOIN
    assert model_mod.Model.extract_feature is box3_engine._extract_feature_joined
    # The guard is what was read: upstream's own method, still the 0.6.17 code.
    assert box3_engine._source_sha(box3_engine._orig_extract_feature) == box3_engine._EXTRACT_FEATURE_SHA
    assert "axis=0" in inspect.getsource(box3_engine._orig_extract_feature)


def test_upstream_raises_on_729_and_1024():
    """The failure being fixed, reproduced on the unpatched method."""
    with pytest.raises(ValueError):
        out = box3_engine._orig_extract_feature(_StubModel(), [_feat(729, 1), _feat(1024, 2)])
        mx.eval(out)


def test_729_and_1024_join_on_the_token_axis():
    a, b = _feat(729, 1), _feat(1024, 2)
    out = _StubModel().extract_feature([a, b])
    assert out.shape == (1, 1753, D)
    assert mx.array_equal(out[0, :729], a[0]).item()
    assert mx.array_equal(out[0, 729:], b[0]).item()
    out_t = _StubModel().extract_feature((a, b))   # a tuple is the same list case upstream
    assert mx.array_equal(out_t, out).item()


def test_same_size_list_is_byte_identical_to_upstream():
    feats = [_feat(1024, 3), _feat(1024, 4), _feat(1024, 5)]
    ours = _StubModel().extract_feature(feats)
    upstream = box3_engine._orig_extract_feature(_StubModel(), feats)
    assert ours.shape == upstream.shape == (3, 1024, D)
    assert ours.dtype == upstream.dtype
    assert mx.array_equal(ours, upstream).item()


def test_single_image_array_is_byte_identical_to_upstream():
    for x in (_feat(729, 6), mx.random.normal((4, 296, D), key=mx.random.key(7))):   # one image; stacked frames
        ours = _StubModel().extract_feature(x)
        upstream = box3_engine._orig_extract_feature(_StubModel(), x)
        assert ours.shape == upstream.shape == x.shape
        assert mx.array_equal(ours, upstream).item()


def test_join_helper_edge_cases():
    j = box3_engine.join_image_features
    one = _feat(5, 8)
    assert mx.array_equal(j([one]), one).item()
    assert j([_feat(3, 9), _feat(4, 10), _feat(5, 11)]).shape == (1, 12, D)
    # same N but a batch of 2 vs 1 is still a mismatch, joined on tokens
    assert j([mx.zeros((2, 3, D)), mx.zeros((1, 3, D))]).shape == (1, 9, D)
    with pytest.raises((ValueError, IndexError)):
        mx.eval(j([]))   # upstream's own behaviour on nothing to join


def test_two_size_features_pass_upstreams_merge_token_check():
    """The joined features feed `_merge_features` (upstream, unpatched): sum(N_i) image tokens, in image order."""
    model = _StubModel(img_context_token_id=7)
    a, b = _feat(729, 12), _feat(1024, 13)
    # prompt: 3 text, image 1's 729 placeholders, 2 text, image 2's 1024 placeholders, 4 text
    ids = [1, 2, 3] + [7] * 729 + [4, 5] + [7] * 1024 + [6, 6, 6, 6]
    input_ids = mx.array([ids])
    embeds = mx.zeros((1, len(ids), D), dtype=mx.float32)
    merged = model._merge_features(embeds, input_ids, 7, model.extract_feature([a, b]), "Image")
    assert merged.shape == embeds.shape
    assert mx.array_equal(merged[0, 3:3 + 729], a[0]).item()
    assert mx.array_equal(merged[0, 3 + 729 + 2:3 + 729 + 2 + 1024], b[0]).item()
    assert mx.array_equal(merged[0, :3], mx.zeros((3, D))).item()
    # a prompt that counts one token short still fails upstream's check (the check is not weakened)
    short = ids[:3] + ids[4:]   # one image placeholder fewer
    with pytest.raises(ValueError, match="does not match feature count"):
        model._merge_features(mx.zeros((1, len(short), D)), mx.array([short]), 7,
                              model.extract_feature([a, b]), "Image")


def test_kill_switch_and_guard_leave_upstream(monkeypatch):
    monkeypatch.setattr(box3_engine, "IMAGE_FEATURE_JOIN_WANTED", False)
    monkeypatch.setattr(model_mod.Model, "extract_feature", box3_engine._orig_extract_feature)
    assert box3_engine._install_image_feature_join().startswith("OFF")
    assert model_mod.Model.extract_feature is box3_engine._orig_extract_feature
    monkeypatch.setattr(box3_engine, "IMAGE_FEATURE_JOIN_WANTED", True)
    monkeypatch.setattr(box3_engine, "_EXTRACT_FEATURE_SHA", "0" * 64)   # "a different mlx-vlm"
    assert box3_engine._install_image_feature_join().startswith("OFF")
    assert model_mod.Model.extract_feature is box3_engine._orig_extract_feature

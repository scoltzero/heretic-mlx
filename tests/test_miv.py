# SPDX-License-Identifier: AGPL-3.0-or-later
"""Round-trip native encoder output through the public model load/save paths."""

import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx_lm.models import qwen3
from mlx_lm.utils import load_model, save_config, save_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from heretic_mlx.config import ExportModifiedMode, HereticMLXConfig, Prompt
from heretic_mlx.miv import find_artifact, native_tools
from heretic_mlx.model import MLXModel
from heretic_mlx.reproduce import save_reproduction_manifest


@pytest.fixture
def tools():
    try:
        return native_tools()
    except RuntimeError as e:
        pytest.skip(str(e))


@pytest.fixture
def source(tmp_path, request):
    path = tmp_path / "source"
    cfg = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 95,
        "num_hidden_layers": 2,
        "vocab_size": 96,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
        "rope_theta": 10000.0,
        **getattr(request, "param", {}),
    }
    mx.random.seed(37)
    model = qwen3.Model(qwen3.ModelArgs.from_dict(cfg))
    model.set_dtype(mx.bfloat16)
    save_model(path, model)
    save_config(cfg, path / "config.json")
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        eos_token="[EOS]",
        chat_template="{{ messages[-1]['content'] }}",
    )
    tok.save_pretrained(path)
    return path


@pytest.mark.parametrize("pretile", [True, False])
@pytest.mark.parametrize(
    "tier", [ExportModifiedMode.MIVFP4, ExportModifiedMode.MIVFP4E]
)
def test_native_round_trip(tools, source: Path, tmp_path: Path, pretile, tier):
    ma, _, encoder = tools
    original = tmp_path / "native"
    if pretile:
        # The normal full-precision export invokes the closed-loop native encoder.
        full = MLXModel(HereticMLXConfig(model=str(source)))
        full.apply_lora_bypass(1)
        target = full.get_layer_targets(0)["mlp.down_proj"][0].get()
        target.set_lora(
            mx.ones((1, target.in_features)) * 0.01,
            mx.ones((target.out_features, 1)) * 0.02,
        )
        full.export(original, tier)
        report = json.loads((original / "model.miv.conversion.json").read_text())
        assert (
            Path(report["artifact"]).is_file()
            and report["closed_loop"]
            and report["tier"] == tier.value
            and target.is_modified
        )
    else:
        # Exercise promoted Q8 projections and the alternate rowsplit layout.
        encoder.quantize_to_mivfp4(
            source,
            original,
            tier=tier.value,
            target_bpw=8.5,
            nax_pretile=False,
            spinquant_steps=2,
            calibration_samples=2,
            calibration_seq_len=8,
        )
    src_file = original / "model.miv"
    source_hash = ma.sha256_file(src_file)
    cfg = HereticMLXConfig(model=str(src_file))
    model = MLXModel(cfg)
    assert model.miv.tier == tier
    other = (
        ExportModifiedMode.MIVFP4E
        if tier == ExportModifiedMode.MIVFP4
        else ExportModifiedMode.MIVFP4
    )
    with pytest.raises(ValueError, match="unavailable for this input"):
        model.export(tmp_path / "wrong-tier", other)
    manifest = model.miv.manifest
    assert manifest["format_features"]["w4a8_macaq_closed_loop"]
    targets = {r.weight_path: r for r in model._all_targets}
    key = "model.layers.0.mlp.down_proj"
    rec = next(r for r in manifest["objects"] if r["name"] == key)
    assert rec["shape"] == [64, 128] and rec["input_transform"] == "fwht64"
    promoted = tier == ExportModifiedMode.MIVFP4E and not pretile
    assert rec["format"].startswith("oq_affine_q8" if promoted else "mivfp4_gauss")
    orig_row = ma.decode_artifact_row(src_file, manifest, key, 2, 0, 95)
    actual_row = np.asarray(targets[key].get().weight[2].astype(mx.float32))
    np.testing.assert_allclose(actual_row, orig_row, atol=0.002, rtol=0.01)

    model.apply_lora_bypass(2)
    noop = model.export(tmp_path / "noop")
    assert ma.sha256_file(noop / "model.miv") == source_hash
    wrapper = targets[key].get()
    a = mx.random.normal((2, 95)) * 0.06
    b = mx.random.normal((64, 2)) * 0.12
    wrapper.set_lora(a, b, row_scale=mx.linspace(0.5, 1.5, 64))
    logical = (
        (
            wrapper.base.weight.astype(mx.float32)
            + wrapper.lora_B.astype(mx.float32) @ wrapper.lora_A.astype(mx.float32)
        )
        * wrapper.row_scale[:, None]
    )[2]
    output = model.export(tmp_path / "edited", ExportModifiedMode.PRESERVE)
    assert wrapper.is_modified and targets[key].get() is wrapper
    summary, edited = ma.read_artifact(output / "model.miv", verify_payload=True)
    assert (output / "model.miv").stat().st_size == src_file.stat().st_size
    assert (
        json.loads((output / "config.json").read_text())["quantization"]["mode"]
        == tier.value
    )
    assert (
        json.loads((output / "model_pack.json").read_text())["quant_format"]
        == tier.value
    )
    model.export(noop)
    assert ma.sha256_file(noop / "model.miv") == ma.sha256_file(output / "model.miv")
    assert (
        summary["payload_verified"]
        and edited["format_features"] == manifest["format_features"]
    )
    assert [
        o["name"]
        for o, e in zip(manifest["objects"], edited["objects"])
        if o["object_sha256"] != e["object_sha256"]
    ] == [key]
    row = np.array(ma.decode_artifact_row(output / "model.miv", edited, key, 2, 0, 95))
    expected = np.asarray(logical)
    assert np.linalg.norm(row - expected) < 0.5 * np.linalg.norm(
        np.array(orig_row) - expected
    )
    basis = manifest["format_features"]["rotation_basis_file"]
    assert ma.sha256_file(output / basis) == ma.sha256_file(original / basis)
    metrics = model.verify_exported_model(
        output, [Prompt("", "hello")], mode=ExportModifiedMode.PRESERVE
    )
    assert np.isfinite(metrics["quant_kl_drift"]) and metrics["delta_gb"] == 0
    manifest_path = save_reproduction_manifest(
        output,
        config=cfg,
        parameters={},
        scores=[],
        modifier_name="test",
        response_prefix="",
    )
    assert json.loads(manifest_path.read_text())["hashes"][
        "model.miv"
    ] == ma.sha256_file(output / "model.miv")
    with pytest.raises(FileExistsError):
        model.export(original)
    assert ma.sha256_file(src_file) == source_hash

    committed = model.export(tmp_path / "merged", keep_lora_active=False)
    assert model.miv.path == committed / "model.miv" and not model._lora_applied
    np.testing.assert_allclose(
        np.asarray(targets[key].get().weight[2].astype(mx.float32)),
        row,
        atol=0.002,
        rtol=0.01,
    )

    # Reject a corrupt rotation basis before inference, and leave the original available.
    (noop / basis).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="rotation basis"):
        MLXModel(HereticMLXConfig(model=str(noop)))


@pytest.mark.parametrize("source", [{"intermediate_size": 128}], indirect=True)
def test_mxfp4_transcode_and_standalone_import(tools, source: Path, tmp_path: Path):
    ma, _, _ = tools
    base, config = load_model(source)
    nn.quantize(base, group_size=32, bits=4, mode="mxfp4")
    config["quantization"] = {"mode": "mxfp4", "group_size": 32, "bits": 4}
    save_model(source, base)
    save_config(config, source / "config.json")
    model = MLXModel(HereticMLXConfig(model=str(source)))
    model.apply_lora_bypass(1)
    mod = model.get_layer_targets(0)["mlp.down_proj"][0].get()
    mod.set_lora(mx.ones((1, 128)) * 0.02, mx.ones((64, 1)) * 0.03)
    output = model.export(tmp_path / "transcoded", ExportModifiedMode.MIVFP4)
    _, manifest = ma.read_artifact(output / "model.miv", verify_payload=True)
    assert manifest["model"]["source_profile"] == "mlx_mxfp4"
    assert "mivfp4_tier" not in manifest["format_features"]
    assert "mivfp4_e2m1_g64_s16_v1" in manifest["format_registry"]

    # An explicit .miv can share the original MLX directory and its tokenizer.
    # Selecting the directory itself must still load the standard safetensors.
    artifact = source / "model.miv"
    shutil.copyfile(output / "model.miv", artifact)
    assert find_artifact(source) is None
    native = MLXModel(HereticMLXConfig(model=str(artifact)))
    assert native.miv.tier == ExportModifiedMode.MIVFP4
    native.apply_lora_bypass(1)
    noop = native.export(tmp_path / "noop")
    assert ma.sha256_file(noop / "model.miv") == ma.sha256_file(artifact)
    ref = native.get_layer_targets(0)["mlp.down_proj"][0]
    key = native.miv.names[ref.weight_path]
    wrapper = ref.get()
    row = ma.decode_artifact_row(artifact, manifest, key, 0, 0, 128)
    np.testing.assert_allclose(
        np.asarray(wrapper.base.weight[0].astype(mx.float32)), row, atol=0.001
    )
    wrapper.set_lora(mx.ones((1, 128)), mx.ones((64, 1)) * 0.05)
    result = native.export(tmp_path / "edited", ExportModifiedMode.MIVFP4)
    _, edited = ma.read_artifact(result / "model.miv", verify_payload=True)
    assert (result / "model.miv").stat().st_size == artifact.stat().st_size
    changed = [
        new
        for old, new in zip(manifest["objects"], edited["objects"], strict=True)
        if old["object_sha256"] != new["object_sha256"]
    ]
    assert [(rec["name"], rec["format"]) for rec in changed] == [
        (key, "mivfp4_e2m1_g64_s16_v1")
    ]
    saved_config = json.loads((result / "config.json").read_text())
    assert (
        saved_config["quantization"]["mode"] == "mivfp4"
        and "quantization_config" not in saved_config
    )
    assert (
        json.loads((result / "model_pack.json").read_text())["quant_format"] == "mivfp4"
    )
    reloaded = MLXModel(HereticMLXConfig(model=str(result)))
    assert mx.all(mx.isfinite(reloaded._forward_last_logits([1, 2]))).item()


@pytest.mark.parametrize("source", [{"tie_word_embeddings": True}], indirect=True)
def test_standalone_rotated_head(tools, source: Path, tmp_path: Path):
    _, _, encoder = tools
    artifact = tmp_path / "rotated.miv"
    encoder.quantize_to_mivfp4(
        source,
        artifact,
        tier="mivfp4",
        spinquant_steps=2,
        calibration_samples=2,
        calibration_seq_len=8,
    )
    shutil.copyfile(source / "config.json", tmp_path / "config.json")
    imported = MLXModel(HereticMLXConfig(model=str(artifact), tokenizer=str(source)))
    assert imported.miv.manifest["format_features"]["spinquant_r1"]
    assert imported.model_config["tie_word_embeddings"] is False
    assert "lm_head" in imported.model
    exported = imported.export(tmp_path / "pack")
    assert (
        json.loads((exported / "config.json").read_text())["tie_word_embeddings"]
        is False
    )

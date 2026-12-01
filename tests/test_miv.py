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
from mlx_lm.tuner.utils import load_adapters
from mlx_lm.utils import load_model, save_config, save_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from heretic_mlx.ara import ARAModifier, ARAParameters
from heretic_mlx.config import ExportModifiedMode, HereticMLXConfig, Prompt
from heretic_mlx.miv import (
    MivLinear,
    MivSwitchLinear,
    _mlx_compatible_config,
    _post_sanitize_miv_weights,
    find_artifact,
    native_tools,
)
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


@pytest.mark.parametrize("source", [{"intermediate_size": 576}], indirect=True)
def test_nax_pretile_phys_k_64_tail_and_low_memory(
    tools, source: Path, tmp_path: Path
):
    """oq_nax_lane_g64_v2 packs physical K = align_up(K, 64) even when padded_k = align_up(K, 128)."""
    ma, _, encoder = tools
    rowsplit = tmp_path / "rowsplit"
    encoder.quantize_to_mivfp4(
        source,
        rowsplit,
        tier="mivfp4e",
        target_bpw=8.5,
        nax_pretile=False,
        spinquant_steps=2,
        calibration_samples=2,
        calibration_seq_len=8,
    )
    pretiled = tmp_path / "pretiled"
    shutil.copytree(rowsplit, pretiled, ignore=shutil.ignore_patterns("model.miv"))
    ma.pretile_artifact(rowsplit / "model.miv", pretiled / "model.miv")

    _, manifest = ma.read_artifact(pretiled / "model.miv")
    rec = next(
        r for r in manifest["objects"] if r["name"] == "model.layers.0.mlp.down_proj"
    )
    assert rec["layout"] == "oq_nax_lane_g64_v2"
    assert rec["shape"] == [64, 576] and rec["padded_k"] == 640

    model = MLXModel(HereticMLXConfig(model=str(pretiled), low_memory=True))
    targets = {r.weight_path: r for r in model._all_targets}
    assert isinstance(targets["model.layers.0.mlp.down_proj"].get(), MivLinear)

    model.apply_lora_bypass(2)
    wrapper = targets["model.layers.0.mlp.down_proj"].get()
    assert isinstance(wrapper.base, MivLinear)
    wrapper.set_lora(mx.ones((2, 576)) * 0.03, mx.ones((64, 2)) * 0.04)
    edited = model.export(tmp_path / "edited", ExportModifiedMode.PRESERVE)
    summary, _ = ma.read_artifact(edited / "model.miv", verify_payload=True)
    assert summary["payload_verified"]
    metrics = model.verify_exported_model(
        edited, [Prompt("", "hello")], mode=ExportModifiedMode.PRESERVE
    )
    assert np.isfinite(metrics["quant_kl_drift"])


def test_closed_loop_ara_and_dual_lora_adapters(tools, source: Path, tmp_path: Path):
    """Closed-loop ARA on low_memory .miv + native rotated ADAPTER & HF ADAPTER_UNROTATED."""
    ma, _, encoder = tools
    pack_dir = tmp_path / "miv_pack"
    encoder.quantize_to_mivfp4(
        source,
        pack_dir,
        tier="mivfp4",
        spinquant_steps=2,
        calibration_samples=2,
        calibration_seq_len=8,
    )
    cfg = HereticMLXConfig(model=str(pack_dir), low_memory=True)
    cfg.ara.lora_rank = 8
    cfg.ara.n_optimization_steps = 2
    cfg.ara.max_iter = 8
    model = MLXModel(cfg)
    assert model.miv.awq_column_scale("model.layers.0.mlp.down_proj", 95) is not None
    assert model.miv.spinquant_r1() is not None

    prompts_g = [Prompt("", "hello") for _ in range(3)]
    prompts_b = [Prompt("", "hello [UNK]") for _ in range(3)]
    # Exercise SpinQuant R1 physical-space winsorization path
    res = model.get_residuals_mean(prompts_g, winsorization_quantile=0.95)
    assert res.shape == (model.num_layers + 1, 64) and mx.all(mx.isfinite(res)).item()

    model.apply_lora_bypass(rank=8)
    good_io = model.get_module_io(prompts_g)
    bad_io = model.get_module_io(prompts_b)
    assert "model.layers.0.mlp.down_proj" in model._cached_module_inputs

    ara = ARAModifier(cfg, model)
    ara.good_module_io = good_io
    ara.bad_module_io = bad_io
    ara.good_prompt_count = len(prompts_g)
    ara.bad_prompt_count = len(prompts_b)
    ara.modify_model(
        ARAParameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=0.5,
            steer_bad_behavior_weight=0.3,
            overcorrect_relative_weight=0.2,
            neighbor_count=2,
        )
    )

    # 1) Closed-loop Woodbury GPTQ + MACaQ pack export (and verify multi-worker spawn pool matches)
    out_pack = model.export(tmp_path / "ara_pack", ExportModifiedMode.PRESERVE)
    summary, _ = ma.read_artifact(out_pack / "model.miv", verify_payload=True)
    assert summary["payload_verified"]
    pack_meta = json.loads((out_pack / "model_pack.json").read_text())
    assert pack_meta["tier"] == "mivfp4" and isinstance(pack_meta["effective_bpw"], float)

    par_dir = tmp_path / "ara_pack_par"
    shutil.copytree(pack_dir, par_dir)
    par_pack = model.miv.__class__(par_dir / "model.miv")
    par_pack.names = dict(model.miv.names)
    modified_map = {
        r.weight_path: r.get() for r in model._all_targets if r.get().is_modified
    }
    mod_in = {k: v.astype(np.float32) for k, v in model._cached_module_inputs.items()}
    par_pack.patch_in_place(modified_map, module_inputs=mod_in, max_workers=2)
    assert ma.sha256_file(par_dir / "model.miv") == ma.sha256_file(out_pack / "model.miv")

    # 2) Rotated m5rt LoRA adapter export (stamps miv_rotation_basis_sha256)
    rot_adapter = model.export(tmp_path / "adapter_rot", ExportModifiedMode.ADAPTER)
    acfg = json.loads((rot_adapter / "adapter_config.json").read_text())
    assert acfg["miv_rotation_basis_sha256"] == model.miv.basis_sha256
    rot_metrics = model.verify_exported_model(
        rot_adapter, prompts_g, mode=ExportModifiedMode.ADAPTER
    )
    assert rot_metrics["quant_kl_drift"] < 1e-3

    # 3) Unrotated standard HF/MLX LoRA adapter export -> load onto unrotated BF16 source!
    unrot_adapter = model.export(
        tmp_path / "adapter_unrot", ExportModifiedMode.ADAPTER_UNROTATED
    )
    unrot_cfg = json.loads((unrot_adapter / "adapter_config.json").read_text())
    assert "miv_rotation_basis_sha256" not in unrot_cfg
    unrot_metrics = model.verify_exported_model(
        unrot_adapter, prompts_g, mode=ExportModifiedMode.ADAPTER_UNROTATED
    )
    assert unrot_metrics["quant_kl_drift"] < 1e-3
    bf16_model, _ = load_model(source)
    before = bf16_model(mx.array([[2, 1]], dtype=mx.int32))[:, -1, :].astype(mx.float32)
    mx.eval(before)
    load_adapters(bf16_model, str(unrot_adapter))
    after = bf16_model(mx.array([[2, 1]], dtype=mx.int32))[:, -1, :].astype(mx.float32)
    mx.eval(after)
    assert mx.all(mx.isfinite(after)).item()
    assert not mx.allclose(before, after, atol=1e-4).item()


@pytest.mark.parametrize("source", [{"intermediate_size": 128}], indirect=True)
def test_mixed_mxfp4_q8_zero_tmp_transcode_and_preflight_guard(
    tools, source: Path, tmp_path: Path
):
    """Mixed MXFP4 + Q8(g=64) transcodes zero-tmp to MIVFP4E and rejects invalid outputs pre-flight."""
    ma, _, _ = tools
    base, config = load_model(source)

    quant_overrides: dict[str, dict] = {}

    def _pred(path: str, mod: nn.Module):
        if not isinstance(mod, nn.Linear):
            return False
        if path.endswith(("o_proj", "lm_head")):
            spec = {"group_size": 64, "bits": 8, "mode": "affine"}
            quant_overrides[path] = spec
            return spec
        return {"group_size": 32, "bits": 4, "mode": "mxfp4"}

    nn.quantize(base, class_predicate=_pred)
    config["quantization"] = {
        "mode": "mxfp4",
        "group_size": 32,
        "bits": 4,
        **quant_overrides,
    }
    save_model(source, base)
    save_config(config, source / "config.json")

    model = MLXModel(HereticMLXConfig(model=str(source)))
    kind, modes = model._miv_source_capabilities()
    assert kind == "mxfp4_q8" and modes == [ExportModifiedMode.MIVFP4E]
    with pytest.raises(ValueError, match="unavailable for this input"):
        model.export(tmp_path / "bad_tier", ExportModifiedMode.MIVFP4)
    assert not (tmp_path / "bad_tier").exists()

    # Pre-flight staged_pack check must fail immediately before encoding if target holds safetensors
    non_miv = tmp_path / "non_miv"
    shutil.copytree(source, non_miv)
    with pytest.raises(FileExistsError):
        model.export(non_miv, ExportModifiedMode.MIVFP4E)

    model.apply_lora_bypass(1)
    mod = model.get_layer_targets(0)["mlp.down_proj"][0].get()
    mod.set_lora(mx.ones((1, 128)) * 0.02, mx.ones((64, 1)) * 0.03)
    out = model.export(tmp_path / "mivfp4e_out", ExportModifiedMode.MIVFP4E)
    summary, manifest = ma.read_artifact(out / "model.miv", verify_payload=True)
    assert summary["payload_verified"]
    assert "oq_affine_q8_g64_bf16_v1" in manifest["format_registry"]
    assert "mivfp4_e2m1_g64_s16_v1" in manifest["format_registry"]
    report = json.loads((out / "model.miv.conversion.json").read_text())
    assert report["artifact_sha256"] == ma.sha256_file(out / "model.miv")


def test_qwen3_8_fallback_post_sanitize_and_miv_switch_linear(
    tools, source: Path, tmp_path: Path
):
    """Architecture remapping, post-sanitize repairs, and 3D MivSwitchLinear MoE gather_mm."""
    _, codec, encoder = tools
    mapped = _mlx_compatible_config(
        {"model_type": "qwen3_8", "text_config": {"model_type": "qwen3_8_text"}}
    )
    assert mapped["model_type"] == "qwen3_5"
    assert mapped["text_config"]["model_type"] == "qwen3_5_text"

    expected = {
        "model.layers.0.linear_attn.conv1d.weight": mx.zeros((16, 4, 1)),
        "model.layers.0.input_layernorm.weight": mx.zeros((16,)),
        "model.layers.0.mlp.experts.switch_mlp.down_proj.weight": mx.zeros((4, 16, 64)),
        "model.layers.0.self_attn.o_a_proj.weight": mx.zeros((2, 8, 16)),
    }
    raw = {
        "model.layers.0.linear_attn.conv1d.weight": mx.ones((16, 1, 4)),
        "model.layers.0.input_layernorm.weight": mx.zeros((16,)),
        "model.layers.0.mlp.switch_mlp.down_proj.weight": mx.ones((4, 16, 64)),
        "model.layers.0.self_attn.o_a_proj.weight": mx.ones((16, 16)),
        "model.layers.0.engram.table.weight": mx.ones((8, 16)),
    }
    fixed = _post_sanitize_miv_weights(
        raw, expected, {"model_type": "qwen3_next"}, basis_meta={"norm_offset": "1.0"}
    )
    assert set(fixed.keys()) == set(expected.keys())
    assert fixed["model.layers.0.linear_attn.conv1d.weight"].shape == (16, 4, 1)
    assert mx.allclose(
        fixed["model.layers.0.input_layernorm.weight"], mx.ones((16,))
    ).item()
    assert fixed["model.layers.0.self_attn.o_a_proj.weight"].shape == (2, 8, 16)

    # Verify MivSwitchLinear 3D MoE gather_mm matches full dequantized expert matmul
    pack_dir = tmp_path / "moe_src"
    encoder.quantize_to_mivfp4(
        source,
        pack_dir,
        tier="mivfp4",
        spinquant_steps=1,
        calibration_samples=2,
        calibration_seq_len=8,
    )
    with codec.MivArtifactReader(pack_dir / "model.miv") as reader:
        obj2d = reader.objects["model.layers.0.mlp.down_proj"]
        planes2d = reader.load_packed_planes_mlx(obj2d)
        # Stack 2 identical experts into a 3D mivfp4_expert_nax_lane_g64_v2 object
        planes3d = {
            "nax_codes": mx.concatenate([planes2d["nax_codes"], planes2d["nax_codes"]]),
            "nax_ms": mx.concatenate([planes2d["nax_ms"], planes2d["nax_ms"]]),
        }
        from dataclasses import replace

        obj3d = replace(
            obj2d,
            layout="mivfp4_expert_nax_lane_g64_v2",
            shape=(2, obj2d.shape[0], obj2d.shape[1]),
        )
        sw = MivSwitchLinear(
            obj3d, planes3d, num_experts=2, out_features=64, in_features=95
        )
        x = mx.random.normal((3, 1, 1, 95)).astype(mx.bfloat16)
        idx = mx.array([[0, 1], [1, 0], [0, 0]], dtype=mx.uint32)
        y_sw = sw(x, idx)
        w_full = codec.fwht64_mlx(
            codec.dequantize_packed_weight_bf16(
                replace(obj3d, shape=(2, obj2d.shape[0], obj2d.padded_k)), planes3d
            ).astype(mx.float32)
        )[:, :64, :95].astype(mx.bfloat16)
        y_ref = mx.gather_mm(x, w_full.swapaxes(-1, -2), rhs_indices=idx)
        mx.eval(y_sw, y_ref)
        np.testing.assert_allclose(
            np.asarray(y_sw.astype(mx.float32)),
            np.asarray(y_ref.astype(mx.float32)),
            atol=0.05,
            rtol=0.02,
        )


def test_vlm_vision_tower_preservation_in_miv(tools, source: Path, tmp_path: Path):
    """VLM model.visual tensors, vision_config, and preprocessor sidecars survive BF16->MIV and MIV->MIV."""
    from mlx_lm.models import qwen3_5

    ma, _, _ = tools
    vlm_src = tmp_path / "vlm_source"
    text_cfg = {
        "model_type": "qwen3_5_text",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "vocab_size": 96,
        "tie_word_embeddings": False,
        "full_attention_interval": 2,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "rope_parameters": {
            "mrope_section": [4, 6, 6],
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
    }
    cfg = {
        "model_type": "qwen3_5",
        "text_config": text_cfg,
        "vision_config": {"hidden_size": 32, "depth": 1, "out_hidden_size": 64},
    }
    mx.random.seed(41)
    vlm_model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(cfg))
    vlm_model.set_dtype(mx.bfloat16)
    save_model(vlm_src, vlm_model)
    weights = dict(mx.load(str(vlm_src / "model.safetensors")))
    weights["model.visual.blocks.0.attn.qkv.weight"] = mx.ones(
        (96, 32), dtype=mx.bfloat16
    )
    weights["model.visual.merger.mlp.0.weight"] = mx.ones((64, 32), dtype=mx.bfloat16)
    mx.save_safetensors(str(vlm_src / "model.safetensors"), weights)
    save_config(cfg, vlm_src / "config.json", keep_vision_config=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (source / f).is_file():
            shutil.copy2(source / f, vlm_src / f)
    (vlm_src / "video_preprocessor_config.json").write_text('{"size": 224}\n')

    # 1) BF16 VLM -> MIVFP4E preserves vision objects, vision_config, and video_preprocessor_config.json
    full = MLXModel(HereticMLXConfig(model=str(vlm_src)))
    full.apply_lora_bypass(1)
    mod = full.get_layer_targets(0)["mlp.down_proj"][0].get()
    mod.set_lora(mx.ones((1, mod.in_features)) * 0.01, mx.ones((mod.out_features, 1)) * 0.02)
    miv_vlm = full.export(tmp_path / "vlm_miv", ExportModifiedMode.MIVFP4E)

    _, manifest = ma.read_artifact(miv_vlm / "model.miv", verify_payload=True)
    vis_recs = {
        r["name"]: r["object_sha256"]
        for r in manifest["objects"]
        if ma._is_non_text_tensor_name(r["name"])
    }
    assert len(vis_recs) == 2
    assert "vision_config" in json.loads((miv_vlm / "config.json").read_text())
    assert (miv_vlm / "video_preprocessor_config.json").is_file()

    # 2) MIV VLM -> edited MIV VLM keeps vision objects byte-exact and allows replacing an older pack
    vlm_loaded = MLXModel(HereticMLXConfig(model=str(miv_vlm), low_memory=True))
    assert vlm_loaded.miv.auxiliary_object_counts.get("vision") == 2
    vlm_loaded.apply_lora_bypass(2)
    t_mod = vlm_loaded.get_layer_targets(1)["attn.o_proj"][0].get()
    t_mod.set_lora(mx.ones((2, t_mod.in_features)) * 0.02, mx.ones((t_mod.out_features, 2)) * 0.03)

    target_dir = tmp_path / "existing_pack"
    shutil.copytree(miv_vlm, target_dir)
    # Simulate an updated tokenizer_config.json (e.g. VLM chat template refresh on same vocab)
    tc = json.loads((miv_vlm / "tokenizer_config.json").read_text())
    tc["extra_vision_tag"] = True
    (miv_vlm / "tokenizer_config.json").write_text(json.dumps(tc, indent=2))

    vlm_loaded.export(target_dir, ExportModifiedMode.PRESERVE)
    summary2, manifest2 = ma.read_artifact(target_dir / "model.miv", verify_payload=True)
    assert summary2["payload_verified"]
    vis_recs2 = {
        r["name"]: r["object_sha256"]
        for r in manifest2["objects"]
        if ma._is_non_text_tensor_name(r["name"])
    }
    assert vis_recs2 == vis_recs
    assert "vision_config" in json.loads((target_dir / "config.json").read_text())
    assert json.loads((target_dir / "tokenizer_config.json").read_text()).get("extra_vision_tag") is True

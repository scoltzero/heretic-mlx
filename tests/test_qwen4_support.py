# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fully offline tests for Qwen4-35B-A3B (qwen4_moe) support: tokenizer subfolder, processor parts, CLI, presets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mlx import nn

from heretic_mlx.cli import _build_parser
from heretic_mlx.config import HereticMLXConfig, validate_tokenizer_subfolder
from heretic_mlx.miv import _mlx_compatible_config
from heretic_mlx.model import MLXModel

REPO_ROOT = Path(__file__).resolve().parents[1]


class _DummyTokenizer:
    eos_token_id = 2
    eos_token_ids = frozenset({2})

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, **kwargs):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [4 + (b % 240) for b in text.encode("utf-8")[:32]] or [4]

    def decode(self, tokens: list[int]) -> str:
        return " ".join(str(t) for t in tokens)


class _FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(4, 4)


class _FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        self.language_model.model.layers = [_FakeLayer()]


# ---------------------------------------------------------------------------
# 1. qwen4_moe class resolution & indexed_attention compatibility
# ---------------------------------------------------------------------------

_TEXT_CFG: dict = {
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 256,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
    "eos_token_id": 2,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 128,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "hc_count": 4,
    "hc_lowrank": 16,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 4,
    "indexer_compress_ratio": 4,
    "ngram_size": 2,
    "heads_per_ngram": 4,
    "ngram_vocab_size_base": 64,
    "ple_embed_dim": 32,
    "ple_layer_ids": [1],
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "indexed_attention",
    ],
}

_MIN_QWEN4_CFG: dict = {"model_type": "qwen4_moe", "text_config": dict(_TEXT_CFG)}

_LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"]


def test_qwen4_moe_resolves_to_qwen4_exp():
    from mlx_lm.utils import _get_classes

    cls, args_cls = _get_classes({"model_type": "qwen4_moe"})
    assert cls.__module__ == "mlx_lm.models.qwen4_exp.model"
    assert args_cls.__name__ == "ModelArgs"


def test_indexed_attention_layer_types_normalized():
    from mlx_lm.models import qwen4_exp

    args = qwen4_exp.ModelArgs.from_dict(
        {"model_type": "qwen4_exp", "text_config": {**_TEXT_CFG, "layer_types": _LAYER_TYPES}}
    )
    # transformers saves QSA layers as "indexed_attention"; mlx normalizes to "full_attention"
    assert args.text.layer_types == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]


# ---------------------------------------------------------------------------
# 2. Tiny qwen4_moe end-to-end: discovery, ARA I/O, residuals, BF16 export
# ---------------------------------------------------------------------------


def test_qwen4_moe_tiny_end_to_end(tmp_path: Path):
    import mlx.core as mx
    from mlx_lm.utils import _get_classes, load_model

    from heretic_mlx.config import ExportModifiedMode, Prompt

    mx.random.seed(123)
    cfg_dict = _MIN_QWEN4_CFG
    model_cls, args_cls = _get_classes(cfg_dict)
    model = model_cls(args_cls.from_dict(cfg_dict))
    mx.eval(model.parameters())

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(cfg_dict))

    tok = _DummyTokenizer()
    cfg = HereticMLXConfig(model=str(model_dir))
    mlx_model = MLXModel(cfg, preloaded=(model, tok, cfg_dict, model_dir))
    assert mlx_model.num_layers == 4

    comp_counts: dict[str, int] = {}
    weight_paths: list[str] = []
    for i in range(4):
        for comp, refs in mlx_model.get_layer_targets(i).items():
            comp_counts[comp] = comp_counts.get(comp, 0) + len(refs)
            weight_paths.extend(r.weight_path for r in refs)
    assert comp_counts["attn.o_proj"] == 4
    assert comp_counts["mlp.down_proj"] == 4
    assert sum(p.endswith("linear_attn.out_proj") for p in weight_paths) == 3
    assert sum(p.endswith("self_attn.o_proj") for p in weight_paths) == 1
    assert sum(p.endswith("mlp.shared_expert.down_proj") for p in weight_paths) == 4

    prompts = [Prompt("sys", f"Qwen4 probe prompt {i}") for i in range(3)]

    mlx_model.apply_lora_bypass(rank=2)
    module_io = mlx_model.get_module_io(prompts)
    assert len(module_io) == 4
    for layer_io in module_io:
        assert "attn.o_proj" in layer_io and "mlp.down_proj" in layer_io
        for comp in ("attn.o_proj", "mlp.down_proj"):
            inp, out = layer_io[comp][0]
            assert inp.shape[0] == 3 and out.shape[0] == 3

    means = mlx_model.get_residuals_mean(prompts)
    assert means.shape == (5, 64)  # 4 layers + embedding, hc_count=4 folded to hidden_size

    pre_logits = mlx_model.get_logits(prompts)
    out_dir = tmp_path / "exported_qwen4"
    mlx_model.export(out_dir, ExportModifiedMode.BF16)
    assert (out_dir / "config.json").is_file()
    assert any(out_dir.glob("*.safetensors"))

    reloaded, reloaded_cfg = load_model(out_dir)
    assert reloaded_cfg["model_type"] == "qwen4_moe"
    reloaded_wrapper = MLXModel(
        cfg, preloaded=(reloaded, tok, reloaded_cfg, out_dir)
    )
    reloaded_logits = reloaded_wrapper.get_logits(prompts)
    max_diff = float(mx.max(mx.abs(reloaded_logits - pre_logits)).item())
    assert max_diff < 1e-4


# ---------------------------------------------------------------------------
# 3. tokenizer_subfolder validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["", "   ", "/abs/path", "../escape", "a/../b", "a\\b"])
def test_validate_tokenizer_subfolder_rejects(bad: str):
    with pytest.raises(ValueError):
        validate_tokenizer_subfolder(bad)


@pytest.mark.parametrize("good", ["tokenizer-compat", "nested/tokenizer-compat"])
def test_validate_tokenizer_subfolder_accepts(good: str):
    assert validate_tokenizer_subfolder(good) == good


def test_validate_tokenizer_subfolder_none():
    assert validate_tokenizer_subfolder(None) is None


def test_config_field_validator_wired():
    with pytest.raises(ValueError):
        HereticMLXConfig(model="org/m", tokenizer_subfolder="../escape")
    cfg = HereticMLXConfig(model="org/m", tokenizer_subfolder="tokenizer-compat")
    assert cfg.tokenizer_subfolder == "tokenizer-compat"
    assert cfg.processor_parts_only is False


# ---------------------------------------------------------------------------
# 4. tokenizer_subfolder loading & missing-folder error
# ---------------------------------------------------------------------------


def _fake_model_dir(tmp_path: Path, subfolder: str | None = None) -> Path:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    if subfolder is not None:
        sub = model_dir / subfolder
        sub.mkdir()
        (sub / "tokenizer_config.json").write_text("{}")
    return model_dir


def test_tokenizer_subfolder_resolves_under_model_dir(tmp_path: Path, monkeypatch):
    model_dir = _fake_model_dir(tmp_path, "tokenizer-compat")
    captured: dict = {}

    def fake_load_model(model_dir, **kwargs):
        captured["model_kwargs"] = kwargs
        return _FakeModel(), {"model_type": "qwen4_moe", "eos_token_id": 2}

    def fake_load_tokenizer(tokenizer_dir, **kwargs):
        captured["tokenizer_dir"] = Path(tokenizer_dir)
        captured["tokenizer_config_extra"] = kwargs.get("tokenizer_config_extra")
        return _DummyTokenizer()

    import heretic_mlx.model as model_mod

    monkeypatch.setattr(model_mod, "mlx_load_model", fake_load_model)
    monkeypatch.setattr(model_mod, "mlx_load_tokenizer", fake_load_tokenizer)

    cfg = HereticMLXConfig(
        model=str(model_dir),
        tokenizer_subfolder="tokenizer-compat",
        trust_remote_code=True,  # must NOT leak into the subfolder tokenizer load
    )
    mlx_model = MLXModel(cfg)

    assert captured["tokenizer_dir"] == model_dir / "tokenizer-compat"
    assert captured["tokenizer_config_extra"] == {"trust_remote_code": False}
    assert mlx_model.tokenizer_dir == model_dir / "tokenizer-compat"


def test_tokenizer_subfolder_missing_raises(tmp_path: Path, monkeypatch):
    model_dir = _fake_model_dir(tmp_path)  # no tokenizer-compat/ subdirectory

    monkeypatch.setattr(
        "heretic_mlx.model.mlx_load_model",
        lambda model_dir, **kwargs: (_FakeModel(), {"model_type": "qwen4_moe"}),
    )
    cfg = HereticMLXConfig(model=str(model_dir), tokenizer_subfolder="tokenizer-compat")
    with pytest.raises(FileNotFoundError):
        MLXModel(cfg)


# ---------------------------------------------------------------------------
# 5. _copy_tokenizer_and_aux_files priority & processor_parts_only
# ---------------------------------------------------------------------------


def _wrapper_with_dirs(tmp_path: Path, processor_parts_only: bool) -> MLXModel:
    model_dir = tmp_path / "src_model"
    model_dir.mkdir()
    (model_dir / "tokenizer_config.json").write_text('{"origin": "root"}')
    (model_dir / "preprocessor_config.json").write_text("{}")
    (model_dir / "video_preprocessor_config.json").write_text("{}")
    (model_dir / "processor_config.json").write_text('{"custom": true}')
    sub = model_dir / "tokenizer-compat"
    sub.mkdir()
    (sub / "tokenizer_config.json").write_text('{"origin": "compat"}')

    cfg = HereticMLXConfig(
        model=str(model_dir),
        tokenizer_subfolder="tokenizer-compat",
        processor_parts_only=processor_parts_only,
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    wrapper = MLXModel(
        cfg,
        preloaded=(_FakeModel(), _DummyTokenizer(), {"model_type": "qwen4_moe"}, model_dir),
    )
    # The preloaded path skips subfolder resolution; mirror what the loader branch does.
    wrapper.tokenizer_dir = sub
    wrapper._copy_tokenizer_and_aux_files(out_dir)
    return wrapper


def test_subfolder_tokenizer_overrides_root(tmp_path: Path):
    _wrapper_with_dirs(tmp_path, processor_parts_only=True)
    content = json.loads((tmp_path / "out" / "tokenizer_config.json").read_text())
    assert content == {"origin": "compat"}


def test_processor_parts_only_skips_custom_processor(tmp_path: Path):
    _wrapper_with_dirs(tmp_path, processor_parts_only=True)
    out = tmp_path / "out"
    assert not (out / "processor_config.json").exists()
    assert (out / "preprocessor_config.json").is_file()
    assert (out / "video_preprocessor_config.json").is_file()


def test_processor_parts_off_keeps_processor(tmp_path: Path):
    _wrapper_with_dirs(tmp_path, processor_parts_only=False)
    assert (tmp_path / "out" / "processor_config.json").is_file()


# ---------------------------------------------------------------------------
# 6. CLI & preset config
# ---------------------------------------------------------------------------


def test_cli_parses_new_flags():
    args = _build_parser().parse_args(
        ["org/m", "--tokenizer-subfolder", "tokenizer-compat", "--processor-parts-only"]
    )
    assert args.tokenizer_subfolder == "tokenizer-compat"
    assert args.processor_parts_only is True


def test_preset_config_loads():
    cfg = HereticMLXConfig.from_toml(REPO_ROOT / "configs" / "qwen4_35b_a3b.toml")
    assert cfg.model == "Qwen/Qwen4-35B-A3B"
    assert cfg.tokenizer_subfolder == "tokenizer-compat"
    assert cfg.processor_parts_only is True


# ---------------------------------------------------------------------------
# 7. miv.py fallback mapping
# ---------------------------------------------------------------------------


def test_miv_fallback_maps_qwen4_moe(monkeypatch):
    from mlx_lm import utils

    monkeypatch.setattr(utils, "MODEL_REMAPPING", {})
    cfg = _mlx_compatible_config(
        {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}
    )
    assert cfg["model_type"] == "qwen4_exp"
    assert cfg["text_config"]["model_type"] == "qwen4_exp_text"


def test_evaluate_existing_model_handles_flattened_target_tokenizer(
    tmp_path: Path, monkeypatch
):
    import heretic_mlx.cli as cli_mod

    for name in ("base", "flattened", "with_sub"):
        (tmp_path / name).mkdir()
    base_dir = _fake_model_dir(tmp_path / "base", "tokenizer-compat")
    flattened_export = _fake_model_dir(tmp_path / "flattened")
    subfolder_target = _fake_model_dir(tmp_path / "with_sub", "tokenizer-compat")

    seen_configs: list[HereticMLXConfig] = []

    class _FakeMLXModel:
        def __init__(self, cfg: HereticMLXConfig):
            seen_configs.append(cfg)
            self.response_prefix = ""

        def detect_response_prefix(self, probe_prompts):
            return ""

    class _FakeEvaluator:
        def __init__(self, cfg: HereticMLXConfig, model):
            self.model = model

        def get_scores(self):
            return []

        def get_paired_records(self, scores):
            return [
                {
                    "name": "KL divergence",
                    "baseline": {"rich_display": "0.0000"},
                    "score": {"rich_display": "0.0000"},
                }
            ]

    monkeypatch.setattr(cli_mod, "MLXModel", _FakeMLXModel)
    monkeypatch.setattr(cli_mod, "Evaluator", _FakeEvaluator)

    cfg = HereticMLXConfig(model=str(base_dir), tokenizer_subfolder="tokenizer-compat")

    cli_mod.evaluate_existing_model(cfg, str(flattened_export))
    assert len(seen_configs) == 2
    assert seen_configs[0].tokenizer_subfolder == "tokenizer-compat"
    assert seen_configs[1].tokenizer_subfolder is None

    seen_configs.clear()
    cli_mod.evaluate_existing_model(cfg, str(subfolder_target))
    assert len(seen_configs) == 2
    assert seen_configs[0].tokenizer_subfolder == "tokenizer-compat"
    assert seen_configs[1].tokenizer_subfolder == "tokenizer-compat"


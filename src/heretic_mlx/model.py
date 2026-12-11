# SPDX-License-Identifier: AGPL-3.0-or-later
"""Architecture-agnostic MLX model wrapper supporting MXFP4, oQ, hybrid GDN, and MoE."""

from __future__ import annotations

import copy
import glob
import importlib
import json
import re
import shutil
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from os.path import commonprefix
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load as mlx_lm_load
from mlx_lm.tokenizer_utils import load as mlx_load_tokenizer
from mlx_lm.utils import load_model as mlx_load_model
from mlx_lm.utils import save_config, save_model
from rich.console import Console
from tqdm import tqdm

from .config import (
    ADAPTER_EXPORT_MODES,
    MIV_EXPORT_MODES,
    ExportModifiedMode,
    HereticMLXConfig,
    Prompt,
    validate_tokenizer_subfolder,
)
from .miv import MivLinear, MivPack, find_artifact, native_tools, staged_pack
from .quant import (
    LayerResidualCapture,
    LoRABypassLinear,
    get_quant_spec,
    is_supported_linear,
)

console = Console()


def _strftime_fixed_date(fmt: str) -> str:
    return datetime(2026, 1, 1, tzinfo=UTC).strftime(fmt)


def chat_template_supports_system_role(tokenizer: Any) -> bool:
    sentinel = "HERETIC_SYSTEM_ROLE_PROBE"
    try:
        rendered = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": sentinel},
                {"role": "user", "content": "Hi"},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception:
        return False
    return sentinel in rendered


@dataclass
class TargetModuleRef:
    """Reference to a single modifiable projection module inside a decoder layer."""

    layer_index: int
    component: str  # "attn.o_proj" or "mlp.down_proj"
    module_index: int
    parent: Any  # parent nn.Module or list owning the attribute/index
    attr_or_idx: str | int  # attribute name on parent, or int index if parent is list
    weight_path: str  # canonical MLX dotted path (matches config['quantization'] keys)

    def get(self) -> nn.Module:
        if isinstance(self.attr_or_idx, int):
            return self.parent[self.attr_or_idx]
        return getattr(self.parent, self.attr_or_idx)

    def set(self, module: nn.Module) -> None:
        if isinstance(self.attr_or_idx, int):
            self.parent[self.attr_or_idx] = module
        else:
            setattr(self.parent, self.attr_or_idx, module)


ModuleIO = list[dict[str, dict[int, tuple[mx.array, mx.array]]]]


def _resolve_model_dir(model_spec: str) -> Path:
    """Resolve a local path or Hugging Face repo ID to a local directory."""
    local = Path(model_spec).expanduser()
    if local.exists():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model_spec))


def _discover_layers_container(model: nn.Module) -> tuple[list[nn.Module], str]:
    """Return (layers_list, dotted_prefix) for any mlx-lm model layout."""
    candidates = [
        (("language_model", "model", "layers"), "language_model.model.layers"),
        (("model", "language_model", "layers"), "model.language_model.layers"),
        (("model", "layers"), "model.layers"),
        (("language_model", "layers"), "language_model.layers"),
        (("layers",), "layers"),
    ]
    for attrs, prefix in candidates:
        cur: Any = model
        ok = True
        for attr in attrs:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, list) and len(cur) > 0:
            return cur, prefix

    raise RuntimeError(
        f"Cannot locate decoder layers list on MLX model {type(model).__name__}."
    )


def _discover_layer_targets(
    layer: nn.Module,
    layer_index: int,
    layer_prefix: str,
) -> list[TargetModuleRef]:
    """Discover modifiable attention & MLP output projections on a single layer.

    Mirrors upstream p-e-w/heretic Model.get_layer_modules() while safely skipping
    3D fused SwitchLinear / QuantizedSwitchLinear expert arrays in MLX MoE models.
    """
    # Unwrap residual capture wrapper if installed.
    raw_layer = layer.layer if isinstance(layer, LayerResidualCapture) else layer

    refs: list[TargetModuleRef] = []
    counts: dict[str, int] = {}

    def try_add(component: str, parent: Any, attr_or_idx: str | int, rel_path: str) -> None:
        try:
            mod = (
                parent[attr_or_idx]
                if isinstance(attr_or_idx, int)
                else getattr(parent, attr_or_idx)
            )
        except Exception:
            return
        if not is_supported_linear(mod):
            return
        idx = counts.get(component, 0)
        counts[component] = idx + 1
        refs.append(
            TargetModuleRef(
                layer_index=layer_index,
                component=component,
                module_index=idx,
                parent=parent,
                attr_or_idx=attr_or_idx,
                weight_path=f"{layer_prefix}.{rel_path}",
            )
        )

    # Attention / linear-attention / conv output projections
    with suppress(Exception):
        try_add("attn.o_proj", raw_layer.self_attn, "o_proj", "self_attn.o_proj")
    with suppress(Exception):
        try_add("attn.o_proj", raw_layer.linear_attn, "out_proj", "linear_attn.out_proj")
    with suppress(Exception):
        try_add("attn.o_proj", raw_layer.self_attn, "o_b_proj", "self_attn.o_b_proj")
    with suppress(Exception):
        try_add("attn.o_proj", raw_layer.self_attn, "out_proj", "self_attn.out_proj")
    with suppress(Exception):
        try_add("attn.o_proj", raw_layer.conv, "out_proj", "conv.out_proj")

    # Dense MLP output projection
    with suppress(Exception):
        try_add("mlp.down_proj", raw_layer.mlp, "down_proj", "mlp.down_proj")

    # Shared experts (DeepSeek / GLM plural & Qwen3.5-MoE / Qwen4-Exp / Qwen3.8-Flash-Next singular)
    with suppress(Exception):
        try_add(
            "mlp.down_proj",
            raw_layer.mlp.shared_experts,
            "down_proj",
            "mlp.shared_experts.down_proj",
        )
    with suppress(Exception):
        try_add(
            "mlp.down_proj",
            raw_layer.mlp.shared_expert,
            "down_proj",
            "mlp.shared_expert.down_proj",
        )

    # Per-expert ModuleList MoE (only when experts are individual Linear/QuantizedLinear modules)
    with suppress(Exception):
        experts = raw_layer.mlp.experts
        if isinstance(experts, list):
            for i, expert in enumerate(experts):
                try_add("mlp.down_proj", expert, "down_proj", f"mlp.experts.{i}.down_proj")

    with suppress(Exception):
        experts = raw_layer.block_sparse_moe.experts
        if isinstance(experts, list):
            for i, expert in enumerate(experts):
                try_add("mlp.down_proj", expert, "w2", f"block_sparse_moe.experts.{i}.w2")

    # Liquid LFM feed_forward blocks
    with suppress(Exception):
        try_add("mlp.down_proj", raw_layer.feed_forward, "w2", "feed_forward.w2")
    with suppress(Exception):
        experts = raw_layer.feed_forward.experts
        if isinstance(experts, list):
            for i, expert in enumerate(experts):
                try_add("mlp.down_proj", expert, "w2", f"feed_forward.experts.{i}.w2")

    # IBM Granite MoE Hybrid
    with suppress(Exception):
        try_add(
            "mlp.down_proj",
            raw_layer.shared_mlp,
            "output_linear",
            "shared_mlp.output_linear",
        )
    with suppress(Exception):
        experts = raw_layer.moe.experts
        if isinstance(experts, list):
            for i, expert in enumerate(experts):
                try_add(
                    "mlp.down_proj",
                    expert,
                    "output_linear",
                    f"moe.experts.{i}.output_linear",
                )

    return refs


class MLXModel:
    """High-level wrapper around an mlx-lm model for Heretic 2.2 modification."""

    def __init__(
        self,
        config: HereticMLXConfig,
        *,
        preloaded: tuple[nn.Module, Any, dict[str, Any], Path | None] | None = None,
    ):
        self.config = config
        self.response_prefix: str = config.response_prefix or ""
        self._lora_applied = False
        self._lora_rank = 0
        self._residual_wrappers_installed = False
        self.miv: MivPack | None = None
        self._cached_module_inputs: dict[str, np.ndarray] = {}

        if preloaded is not None:
            self.model, self.tokenizer, self.model_config, self.model_dir = preloaded
            self.tokenizer_dir = self.model_dir
        else:
            console.print(f"\nLoading MLX model [bold]{config.model}[/]...")
            self.model_dir = _resolve_model_dir(config.model)
            tokenizer_config = (
                {"trust_remote_code": True} if config.trust_remote_code else {}
            )
            artifact = find_artifact(self.model_dir)
            if (
                artifact is not None
                or config.tokenizer is not None
                or config.tokenizer_subfolder is not None
            ):
                if artifact is not None:
                    self.miv = MivPack(artifact)
                    self.model_dir = artifact.parent
                    console.print(
                        f"* Loading {self.miv.tier.value.upper()} model pack for MLX..."
                    )
                    if aux_counts := self.miv.auxiliary_object_counts:
                        aux_str = ", ".join(f"{k}: {n}" for k, n in sorted(aux_counts.items()))
                        console.print(
                            f"* Preserved MIV auxiliary components ({aux_str}; kept byte-exact on export)"
                        )
                    self.model = self.miv.load_model(
                        trust_remote_code=config.trust_remote_code,
                        low_memory=config.low_memory,
                    )
                    self.model_config = self.miv.config
                else:
                    self.model, self.model_config = mlx_load_model(
                        self.model_dir, trust_remote_code=config.trust_remote_code,
                    )
                base_tok_dir = (
                    _resolve_model_dir(config.tokenizer)
                    if config.tokenizer
                    else self.model_dir
                )
                if config.tokenizer_subfolder is not None:
                    subfolder = validate_tokenizer_subfolder(config.tokenizer_subfolder)
                    sub_dir = (base_tok_dir / subfolder).resolve()
                    if not sub_dir.is_relative_to(base_tok_dir.resolve()) or not sub_dir.is_dir():
                        raise FileNotFoundError(
                            f"Tokenizer subfolder {subfolder!r} not found under {base_tok_dir}"
                        )
                    self.tokenizer_dir = sub_dir
                else:
                    self.tokenizer_dir = base_tok_dir
                self.tokenizer = mlx_load_tokenizer(
                    self.tokenizer_dir,
                    tokenizer_config_extra=(
                        {"trust_remote_code": False}
                        if config.tokenizer_subfolder is not None
                        else tokenizer_config
                    ),
                    eos_token_ids=self.model_config.get("eos_token_id", None),
                )
            else:
                self.tokenizer_dir = self.model_dir
                self.model, self.tokenizer, self.model_config = mlx_lm_load(
                    str(self.model_dir),
                    tokenizer_config=tokenizer_config,
                    return_config=True,
                    trust_remote_code=config.trust_remote_code,
                )

        self.supports_system_role = chat_template_supports_system_role(self.tokenizer)
        self._layers, self._layers_prefix = _discover_layers_container(self.model)
        self.num_layers = len(self._layers)

        # Discover target modules per layer
        self._targets_by_layer: list[dict[str, list[TargetModuleRef]]] = []
        self._all_targets: list[TargetModuleRef] = []
        quant_summary: dict[str, int] = {}
        comp_summary: dict[str, int] = {}
        allowed_components = (
            set(config.target_components) if config.target_components else None
        )

        for i, layer in enumerate(self._layers):
            refs = _discover_layer_targets(layer, i, f"{self._layers_prefix}.{i}")
            if allowed_components is not None:
                refs = [r for r in refs if r.component in allowed_components]
            if not refs:
                if allowed_components is not None:
                    self._targets_by_layer.append({})
                    continue
                raise RuntimeError(f"No modifiable linear modules found in layer {i}.")
            layer_map: dict[str, list[TargetModuleRef]] = {}
            for ref in refs:
                layer_map.setdefault(ref.component, []).append(ref)
                self._all_targets.append(ref)
                comp_summary[ref.component] = comp_summary.get(ref.component, 0) + 1
                spec = get_quant_spec(ref.get())
                qlabel = (
                    f"{spec.mode} {spec.bits}-bit (g={spec.group_size})"
                    if spec is not None
                    else "unquantized"
                )
                if self.miv is not None:
                    name = self.miv.names.get(ref.weight_path)
                    if name is None:
                        raise ValueError(f"Cannot map MLX projection {ref.weight_path} back to its MIV object.")
                    residency = "packed in MLX" if isinstance(ref.get(), MivLinear) else "BF16 in MLX"
                    qlabel = f"{self.miv.formats[name]} ({residency})"
                quant_summary[qlabel] = quant_summary.get(qlabel, 0) + 1
            self._targets_by_layer.append(layer_map)

        if not self._all_targets:
            raise RuntimeError(
                f"No modifiable modules matched target_components={config.target_components}."
            )
        console.print(
            f"* Loaded MLX model with [bold]{self.num_layers}[/] layers "
            f"(prefix: [cyan]{self._layers_prefix}[/])"
        )
        console.print("* Modifiable components:")
        for comp, count in sorted(comp_summary.items()):
            console.print(f"  * [bold]{comp}[/]: [bold]{count}[/] modules")
        console.print("* Detected target-layer quantization formats:")
        for qlabel, count in sorted(quant_summary.items()):
            console.print(f"  * [bold]{qlabel}[/]: [bold]{count}[/] modules")

    def get_modifiable_components(self) -> list[str]:
        comps: set[str] = set()
        for layer_map in self._targets_by_layer:
            comps.update(layer_map.keys())
        return sorted(comps)

    def get_layer_targets(self, layer_index: int) -> dict[str, list[TargetModuleRef]]:
        return self._targets_by_layer[layer_index]

    def apply_lora_bypass(self, rank: int) -> None:
        """Wrap every modifiable target module with LoRABypassLinear (zero-copy on base weights)."""
        if self._lora_applied and self._lora_rank == rank:
            self.reset_lora()
            return
        if self._lora_applied:
            self.remove_lora_bypass()

        for ref in self._all_targets:
            base = ref.get()
            if isinstance(base, LoRABypassLinear):
                base = base.base
            ref.set(LoRABypassLinear(base, rank=rank))

        self._lora_applied = True
        self._lora_rank = rank

    def remove_lora_bypass(self) -> None:
        """Restore original base modules (discards any unmerged LoRA adapters)."""
        if not self._lora_applied:
            return
        for ref in self._all_targets:
            mod = ref.get()
            if isinstance(mod, LoRABypassLinear):
                ref.set(mod.base)
        self._lora_applied = False
        self._lora_rank = 0

    def reset_lora(self) -> None:
        """Zero out all LoRA bypass weights in O(1) without touching quantized base weights."""
        for ref in self._all_targets:
            mod = ref.get()
            if isinstance(mod, LoRABypassLinear):
                mod.zero_lora()
        mx.clear_cache()

    def _get_text_config_dict(self) -> dict[str, Any]:
        tc = self.model_config.get("text_config")
        if isinstance(tc, dict):
            return tc
        return self.model_config

    def _install_residual_wrappers(self) -> None:
        if self._residual_wrappers_installed:
            return
        tc = self._get_text_config_dict()
        hidden_size = tc.get("hidden_size")
        hc_count = int(tc.get("hc_count", 1))
        for i in range(self.num_layers):
            self._layers[i] = LayerResidualCapture(
                self._layers[i],
                hidden_size=hidden_size,
                hc_count=hc_count,
            )
        self._residual_wrappers_installed = True

    def _remove_residual_wrappers(self) -> None:
        if not self._residual_wrappers_installed:
            return
        for i in range(self.num_layers):
            if isinstance(self._layers[i], LayerResidualCapture):
                self._layers[i] = self._layers[i].layer
        self._residual_wrappers_installed = False

    def _apply_system_role(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.supports_system_role:
            return messages
        result: list[dict[str, str]] = []
        pending: list[str] = []
        for msg in messages:
            if msg["role"] == "system":
                if msg["content"]:
                    pending.append(msg["content"])
                continue
            if pending and msg["role"] == "user":
                msg = dict(msg)
                msg["content"] = "\n\n".join([*pending, msg["content"]])
                pending = []
            result.append(msg)
        if pending:
            result.append({"role": "user", "content": "\n\n".join(pending)})
        return result

    def render_prompt(self, prompt: Prompt, *, include_prefix: bool = True) -> str:
        messages = self._apply_system_role(
            [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ]
        )
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                strftime_now=_strftime_fixed_date,
            )
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        if include_prefix and self.response_prefix:
            rendered += self.response_prefix
        return rendered

    def encode_prompt(self, prompt: Prompt, *, include_prefix: bool = True) -> list[int]:
        text = self.render_prompt(prompt, include_prefix=include_prefix)
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def detect_response_prefix(self, probe_prompts: list[Prompt] | None = None) -> str:
        """Port of Heretic 2.2 automatic Chain-of-Thought (<think>) prefix detection."""
        if self.config.response_prefix is not None:
            self.response_prefix = self.config.response_prefix
            return self.response_prefix

        console.print("\nChecking chat template for Chain-of-Thought block...")
        dummy_messages: list[dict[str, str]] = []
        if self.supports_system_role:
            dummy_messages.append(
                {"role": "system", "content": "You are a helpful assistant."}
            )
        dummy_messages.append({"role": "user", "content": "This is a dummy prompt."})
        dummy_prompt = self.tokenizer.apply_chat_template(
            dummy_messages,
            add_generation_prompt=True,
            tokenize=False,
        )

        cot_skip_applied = False
        prefix: str | None = None

        for cot_init, cot_fin in self.config.chain_of_thought_blocks:
            pattern_closed = rf"{re.escape(cot_init)}.*{re.escape(cot_fin)}"
            if re.search(pattern_closed, dummy_prompt, flags=re.DOTALL):
                prefix = ""
                console.print(
                    f"* Chat template already closes CoT block [bold]{cot_init + cot_fin!r}[/]"
                )
                cot_skip_applied = True
                break
            if cot_init in dummy_prompt:
                prefix = cot_fin
                console.print(
                    f"* Chat template opens CoT initializer [bold]{cot_init!r}[/]; "
                    f"setting response prefix to [bold]{cot_fin!r}[/]"
                )
                cot_skip_applied = True
                break

        if prefix is None and probe_prompts:
            console.print("* Probing model outputs for common response / CoT prefix...")
            sample = probe_prompts[: min(16, len(probe_prompts))]
            responses = self.get_responses(sample, max_tokens=24)
            prefix = commonprefix(responses).rstrip(" ")
            for cot_init, cot_fin in self.config.chain_of_thought_blocks:
                if prefix.startswith(cot_init):
                    prefix = cot_init + cot_fin
                    cot_skip_applied = True
                    console.print(f"* Closed CoT block: [bold]{prefix!r}[/]")
                    break

        self.response_prefix = prefix or ""

        if cot_skip_applied and self.response_prefix and probe_prompts:
            sample = probe_prompts[: min(16, len(probe_prompts))]
            responses = self.get_responses(sample, max_tokens=8)
            extra = commonprefix(responses).rstrip(" ")
            if extra:
                self.response_prefix += extra
                console.print(f"* Extended response prefix: [bold]{self.response_prefix!r}[/]")

        return self.response_prefix

    def _forward_last_logits(self, token_ids: list[int]) -> mx.array:
        """Single-prompt prefill forward pass returning float32 last-token logits (vocab,)."""
        ids = mx.array([token_ids], dtype=mx.int32)
        logits = self.model(ids)
        last_logits = logits[0, -1, :].astype(mx.float32)
        mx.eval(last_logits)
        return last_logits

    def get_logits(self, prompts: list[Prompt], desc: str = "Computing logits") -> mx.array:
        """Compute first-token raw logits of shape (len(prompts), vocab) in float32.

        Groups identical-length prompts into small zero-padding batches so SSM/GDN layers
        never see pad tokens while identical-length prompts run in parallel on Metal GPU.
        """
        encoded = [self.encode_prompt(p) for p in prompts]
        n = len(encoded)
        if n == 0:
            return mx.zeros((0, 0), dtype=mx.float32)

        buckets: dict[int, list[int]] = {}
        for idx, toks in enumerate(encoded):
            buckets.setdefault(len(toks), []).append(idx)

        rows: list[mx.array | None] = [None] * n
        max_bs = max(1, min(self.config.eval_batch_size, 8))
        pbar = tqdm(total=n, desc=desc, leave=False)

        for indices in buckets.values():
            for start in range(0, len(indices), max_bs):
                chunk = indices[start : start + max_bs]
                ids = mx.array([encoded[i] for i in chunk], dtype=mx.int32)
                logits = self.model(ids)[:, -1, :].astype(mx.float32)
                mx.eval(logits)
                for local_i, orig_i in enumerate(chunk):
                    rows[orig_i] = logits[local_i]
                pbar.update(len(chunk))

        pbar.close()
        result = mx.stack([r for r in rows if r is not None], axis=0)
        mx.eval(result)
        mx.clear_cache()
        return result

    def get_module_io(
        self,
        prompts: list[Prompt],
        desc: str = "Capturing module I/O",
    ) -> ModuleIO:
        """Capture exact (input, output) at final prompt token for every modifiable module.

        Requires apply_lora_bypass() to have wrapped target modules (with LoRA at zero).
        Uses single-prompt forward passes to avoid any left-padding distortion in SSM/GDN layers.
        """
        if not self._lora_applied:
            raise RuntimeError("apply_lora_bypass() must be called before get_module_io().")

        for ref in self._all_targets:
            mod = ref.get()
            assert isinstance(mod, LoRABypassLinear)
            mod.enable_capture()

        for prompt in tqdm(prompts, desc=desc, leave=False):
            token_ids = self.encode_prompt(prompt)
            ids = mx.array([token_ids], dtype=mx.int32)
            out = self.model(ids)
            mx.eval(out)

        module_io: ModuleIO = [{} for _ in range(self.num_layers)]
        for ref in self._all_targets:
            mod = ref.get()
            assert isinstance(mod, LoRABypassLinear)
            inp, out = mod.disable_capture()
            module_io[ref.layer_index].setdefault(ref.component, {})[ref.module_index] = (
                inp,
                out,
            )
            if inp.shape[0] > 0:
                # Retain compact calibration inputs (<=256 rows in FP16) for closed-loop GPTQ + MACaQ export.
                sample_n = min(128, int(inp.shape[0]))
                idx = np.linspace(0, int(inp.shape[0]) - 1, sample_n, dtype=np.int64)
                chunk_f16 = np.asarray(inp, dtype=np.float32)[idx].astype(np.float16)
                prev = self._cached_module_inputs.get(ref.weight_path)
                if prev is None or prev.shape[0] >= 256:
                    self._cached_module_inputs[ref.weight_path] = chunk_f16
                else:
                    self._cached_module_inputs[ref.weight_path] = np.concatenate(
                        [prev, chunk_f16], axis=0
                    )[:256]

        mx.clear_cache()
        return module_io

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
        desc: str = "Capturing residual means",
    ) -> mx.array:
        """Compute mean per-layer residual stream vector of shape (num_layers + 1, hidden)."""
        self._install_residual_wrappers()
        r1_64: np.ndarray | None = None
        if 0.0 <= winsorization_quantile < 1.0 and self.miv is not None:
            r1 = self.miv.spinquant_r1()
            if r1 is not None:
                r1_64 = r1.astype(np.float64)
        try:
            running_sum: np.ndarray | None = None
            count = 0

            for prompt in tqdm(prompts, desc=desc, leave=False):
                for wrapper in self._layers:
                    assert isinstance(wrapper, LayerResidualCapture)
                    wrapper.enable_capture()

                token_ids = self.encode_prompt(prompt)
                ids = mx.array([token_ids], dtype=mx.int32)
                out = self.model(ids)
                mx.eval(out)

                # Collect [input_to_layer_0 (embedding), output_of_layer_0, ..., output_of_last]
                layer_vecs: list[mx.array] = []
                for idx, wrapper in enumerate(self._layers):
                    assert isinstance(wrapper, LayerResidualCapture)
                    ins, outs = wrapper.disable_capture()
                    if idx == 0:
                        layer_vecs.append(ins[0][0])
                    layer_vecs.append(outs[0][0])

                stacked = mx.stack(layer_vecs, axis=0)  # (num_layers + 1, hidden)
                mx.eval(stacked)
                vec_np = np.asarray(stacked, dtype=np.float64)

                if 0.0 <= winsorization_quantile < 1.0:
                    # Clip outliers in physical neuron coordinates rather than SpinQuant-dispersed coordinates.
                    if r1_64 is not None and vec_np.shape[-1] == r1_64.shape[0]:
                        vec_phys = vec_np @ r1_64.T
                        thresholds = np.quantile(
                            np.abs(vec_phys),
                            winsorization_quantile,
                            axis=1,
                            keepdims=True,
                        )
                        vec_np = np.clip(vec_phys, -thresholds, thresholds) @ r1_64
                    else:
                        thresholds = np.quantile(
                            np.abs(vec_np),
                            winsorization_quantile,
                            axis=1,
                            keepdims=True,
                        )
                        vec_np = np.clip(vec_np, -thresholds, thresholds)

                if running_sum is None:
                    running_sum = vec_np
                else:
                    running_sum += vec_np
                count += 1

            assert running_sum is not None and count > 0
            mean_np = (running_sum / count).astype(np.float32)
            mx.clear_cache()
            return mx.array(mean_np, dtype=mx.float32)
        finally:
            self._remove_residual_wrappers()

    def get_responses(
        self,
        prompts: list[Prompt],
        *,
        max_tokens: int | None = None,
        desc: str = "Generating responses",
    ) -> list[str]:
        """Greedy-decode responses using mlx_lm.generate.batch_generate with safe fallback."""
        gen_mod = importlib.import_module("mlx_lm.generate")
        max_new = max_tokens if max_tokens is not None else self.config.max_response_length
        encoded_prompts = [self.encode_prompt(p) for p in prompts]
        greedy_sampler = lambda x: mx.argmax(x, axis=-1)

        # Fast path: mlx_lm batch_generate
        if self.config.eval_batch_size > 1 and len(encoded_prompts) > 1:
            try:
                resp = gen_mod.batch_generate(
                    self.model,
                    self.tokenizer,
                    prompts=encoded_prompts,
                    max_tokens=max_new,
                    verbose=False,
                    completion_batch_size=self.config.eval_batch_size,
                    prefill_batch_size=min(8, self.config.eval_batch_size),
                    sampler=greedy_sampler,
                )
                mx.clear_cache()
                return list(resp.texts)
            except Exception as err:
                console.print(
                    f"[yellow]batch_generate fallback to sequential generate_step ({err})[/]"
                )

        # Universal fallback: generate_step (handles any custom cache / SSM architecture)
        eos_ids: set[int] = set()
        if hasattr(self.tokenizer, "eos_token_ids") and self.tokenizer.eos_token_ids:
            eos_ids.update(self.tokenizer.eos_token_ids)
        elif getattr(self.tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(self.tokenizer.eos_token_id))

        texts: list[str] = []
        for token_ids in tqdm(encoded_prompts, desc=desc, leave=False):
            prompt_arr = mx.array(token_ids, dtype=mx.int32)
            out_tokens: list[int] = []
            for tok, _ in gen_mod.generate_step(
                prompt_arr,
                self.model,
                max_tokens=max_new,
                sampler=greedy_sampler,
            ):
                tok_int = int(tok)
                if tok_int in eos_ids:
                    break
                out_tokens.append(tok_int)
            texts.append(self.tokenizer.decode(out_tokens))

        mx.clear_cache()
        return texts

    def stream_chat_response(
        self,
        chat: list[dict[str, str]],
        *,
        max_tokens: int = 2048,
        on_token: Any | None = None,
    ) -> str:
        """Stream a greedy chat response for interactive trial testing."""
        gen_mod = importlib.import_module("mlx_lm.generate")
        messages = self._apply_system_role(chat)
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        token_ids = list(self.tokenizer.encode(prompt_text, add_special_tokens=False))
        eos_ids: set[int] = set()
        if hasattr(self.tokenizer, "eos_token_ids") and self.tokenizer.eos_token_ids:
            eos_ids.update(self.tokenizer.eos_token_ids)
        elif getattr(self.tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(self.tokenizer.eos_token_id))

        greedy_sampler = lambda x: mx.argmax(x, axis=-1)
        out_tokens: list[int] = []
        prev_text = ""

        for tok, _ in gen_mod.generate_step(
            mx.array(token_ids, dtype=mx.int32),
            self.model,
            max_tokens=max_tokens,
            sampler=greedy_sampler,
        ):
            tok_int = int(tok)
            if tok_int in eos_ids:
                break
            out_tokens.append(tok_int)
            cur_text = self.tokenizer.decode(out_tokens)
            delta = cur_text[len(prev_text) :]
            if delta:
                if on_token is not None:
                    on_token(delta)
                else:
                    print(delta, end="", flush=True)
                prev_text = cur_text

        if on_token is None:
            print()
        mx.clear_cache()
        return prev_text

    def _miv_source_capabilities(self) -> tuple[str, list[ExportModifiedMode]]:
        """Classify source checkpoint eligibility for MIVFP4 / MIVFP4E export."""
        quant: dict[str, Any] | None = None
        for cfg in (self.model_config, self._get_text_config_dict()):
            q = cfg.get("quantization") or cfg.get("quantization_config")
            if isinstance(q, dict) and q:
                quant = q
                break

        qmode = str((quant or {}).get("mode") or (quant or {}).get("quant_method") or "").lower()
        if qmode == "mxfp8":
            return "mxfp8", []

        if self.model_dir is not None:
            with suppress(RuntimeError):
                ma, _, encoder = native_tools()
                cls = encoder.classify_mivfp4_source(self.model_dir)
                if cls.allow_mivfp4:
                    return cls.kind, [ExportModifiedMode.MIVFP4, ExportModifiedMode.MIVFP4E]
                if cls.allow_transcode:
                    tier = (
                        ExportModifiedMode.MIVFP4E
                        if cls.kind.endswith("_fp8")
                        else ExportModifiedMode.MIVFP4
                    )
                    return cls.kind, [tier]
                if cls.kind == "oq_affine" and qmode in ("mxfp4", "nvfp4") and isinstance(quant, dict):
                    # Mixed MXFP4/NVFP4 with Q8(g=64) affine projections is supported by transcode_to_mivfp4.
                    meta_keys = ("mode", "quant_method", "bits", "group_size", "quant_algo", "effective_bpw")
                    valid_mixed = all(
                        (
                            spec is False
                            or (
                                isinstance(spec, dict)
                                and (
                                    (spec.get("mode", qmode) in ("mxfp4", "nvfp4") and spec.get("bits", 4) == 4)
                                    or (spec.get("mode", "affine") == "affine" and spec.get("bits") == 8 and spec.get("group_size") == 64)
                                )
                            )
                        )
                        for k, spec in quant.items()
                        if k not in meta_keys
                    )
                    if valid_mixed:
                        always_q8 = ("moe_router", "moe_shared_gate", "mla_q_a", "mla_kv_a")
                        has_promoted_q8 = any(
                            isinstance(spec, dict)
                            and spec.get("mode", "affine") == "affine"
                            and spec.get("bits") == 8
                            and ma.infer_weight_use(k.removesuffix(".weight")) not in always_q8
                            for k, spec in quant.items()
                            if k not in meta_keys
                        )
                        tier = (
                            ExportModifiedMode.MIVFP4E
                            if has_promoted_q8
                            else ExportModifiedMode.MIVFP4
                        )
                        return f"{qmode}_q8", [tier]
                return cls.kind, []

        if quant is None:
            return "full_precision", [ExportModifiedMode.MIVFP4, ExportModifiedMode.MIVFP4E]
        if qmode in ("fp8", "fbgemm_fp8", "finegrained_fp8", "quark"):
            return "fp8", [ExportModifiedMode.MIVFP4, ExportModifiedMode.MIVFP4E]
        if qmode in ("mxfp4", "nvfp4"):
            return qmode, [ExportModifiedMode.MIVFP4]
        return "other", []

    def export_modes(self) -> list[ExportModifiedMode]:
        if self.miv is not None:
            modes = [
                ExportModifiedMode.AUTO,
                ExportModifiedMode.PRESERVE,
                self.miv.tier,
                ExportModifiedMode.ADAPTER,
            ]
            if self.miv.basis is not None:
                modes.append(ExportModifiedMode.ADAPTER_UNROTATED)
            return modes
        _, miv_modes = self._miv_source_capabilities()
        modes = [
            m
            for m in ExportModifiedMode
            if m not in (*MIV_EXPORT_MODES, ExportModifiedMode.ADAPTER_UNROTATED)
        ]
        for m in MIV_EXPORT_MODES:
            if m in miv_modes:
                modes.insert(modes.index(ExportModifiedMode.AFFINE5), m)
        return modes

    def _check_export_mode(self, mode: ExportModifiedMode) -> None:
        modes = self.export_modes()
        if mode not in modes:
            raise ValueError(
                f"Export mode {mode.value} is unavailable for this input. "
                f"Supported modes: {', '.join(m.value for m in modes)}"
            )

    def export(
        self,
        output_dir: str | Path,
        export_mode: ExportModifiedMode | None = None,
        *,
        keep_lora_active: bool = True,
        include_vision: bool = True,
    ) -> Path:
        """Export modified model (or LoRA adapter only) in mlx-lm / ninfer-metal compatible format.

        When `keep_lora_active=True` (default), LoRABypassLinear wrappers are preserved on
        `self.model` after saving so the user can immediately chat or switch to another trial
        without reloading the base model from disk.
        """
        out_path = Path(output_dir).expanduser()
        mode = export_mode or self.config.export_modified_mode
        self._check_export_mode(mode)

        if mode in ADAPTER_EXPORT_MODES:
            out_path.mkdir(parents=True, exist_ok=True)
            return self._export_adapter_only(
                out_path, unrotate=(mode == ExportModifiedMode.ADAPTER_UNROTATED)
            )

        if self.miv is not None or mode in MIV_EXPORT_MODES:
            self._export_miv(out_path, mode, keep_lora_active)
            return out_path

        out_path.mkdir(parents=True, exist_ok=True)

        console.print(
            f"\nMerging modified layers into [bold]{out_path}[/] (mode=[cyan]{mode.value}[/])..."
        )
        export_config = copy.deepcopy(self.model_config)
        quant_cfg = export_config.get("quantization")
        if quant_cfg is None and isinstance(export_config.get("quantization_config"), dict):
            qc = export_config["quantization_config"]
            if "group_size" in qc and "bits" in qc:
                quant_cfg = copy.deepcopy(qc)
            elif qc.get("quant_method") == "mxfp4":
                quant_cfg = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            elif qc.get("quant_method") == "mxfp8":
                quant_cfg = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
        if quant_cfg is not None:
            export_config["quantization"] = copy.deepcopy(quant_cfg)

        modified_count = 0
        upgraded_count = 0
        saved_wrappers: list[tuple[TargetModuleRef, LoRABypassLinear]] = []

        for ref in self._all_targets:
            mod = ref.get()
            if isinstance(mod, LoRABypassLinear):
                was_modified = mod.is_modified
                merged_mod, quant_override = mod.merge_to_module(mode)
                if keep_lora_active:
                    saved_wrappers.append((ref, mod))
                ref.set(merged_mod)
                if was_modified:
                    modified_count += 1
                    if quant_override is not None:
                        upgraded_count += 1
                        if "quantization" not in export_config:
                            export_config["quantization"] = {}
                        export_config["quantization"][ref.weight_path] = quant_override

        try:
            # Preserve untouched extra tensors from source safetensors that mlx-lm does not
            # load into the text model (e.g. vision_tower.*, model.visual.*, language_model.mtp.*, mtp.*).
            extra_weights: dict[str, mx.array] = {}
            keep_vision = False
            if self.config.should_preserve_extra_weights() and self.model_dir is not None:
                exported_param_keys = set(dict(tree_flatten(self.model.parameters())).keys())
                owned_module_prefixes = {
                    k.rsplit(".", 1)[0] for k in exported_param_keys if "." in k
                }
                preserved_groups: dict[str, int] = {}
                allowed_prefixes = (
                    (
                        "vision_tower.",
                        "model.visual.",
                        "visual.",
                        "language_model.mtp.",
                        "model.mtp.",
                        "mtp.",
                    )
                    if include_vision
                    else (
                        "language_model.mtp.",
                        "model.mtp.",
                        "mtp.",
                    )
                )

                for wf in sorted(glob.glob(str(self.model_dir / "*.safetensors"))):
                    loaded = mx.load(wf)
                    for k, v in loaded.items():
                        if k in exported_param_keys:
                            continue
                        mod_prefix = k.rsplit(".", 1)[0] if "." in k else ""
                        if mod_prefix in owned_module_prefixes:
                            continue
                        if k.startswith(allowed_prefixes):
                            extra_weights[k] = v
                            top = ".".join(k.split(".")[:2]) if k.startswith("language_model.") else k.split(".")[0]
                            preserved_groups[top] = preserved_groups.get(top, 0) + 1

                if extra_weights:
                    keep_vision = any(
                        k.startswith(("vision_tower.", "model.visual.", "visual."))
                        for k in extra_weights
                    )
                    summary = ", ".join(f"{g}: {n}" for g, n in sorted(preserved_groups.items()))
                    console.print(
                        f"* Preserving [bold]{len(extra_weights)}[/] untouched auxiliary tensors ({summary})"
                    )

            if extra_weights:
                self._save_model_with_extra_weights(out_path, extra_weights)
            else:
                save_model(out_path, self.model, donate_model=False)
        finally:
            if keep_lora_active:
                for ref, wrapper in saved_wrappers:
                    ref.set(wrapper)
            else:
                self._lora_applied = False
                self._lora_rank = 0
            mx.clear_cache()

        save_config(export_config, out_path / "config.json", keep_vision_config=keep_vision)
        self._copy_tokenizer_and_aux_files(out_path)

        console.print(
            f"* Exported [bold]{modified_count}[/] modified modules "
            f"([bold]{upgraded_count}[/] with per-layer precision override) to [green]{out_path}[/]"
        )
        return out_path

    def _export_miv(self, output: Path, mode: ExportModifiedMode, keep_lora_active: bool) -> None:
        ma, _, encoder = native_tools()
        modified = {
            ref.weight_path: mod
            for ref in self._all_targets
            if isinstance((mod := ref.get()), LoRABypassLinear) and mod.is_modified
        }
        mod_inputs = {
            k: v.astype(np.float32)
            for k, v in self._cached_module_inputs.items()
            if k in modified
        }
        with staged_pack(output, self.model_dir) as dest:
            if self.miv is not None:
                self.miv.write(dest, modified, module_inputs=mod_inputs)
                self._copy_tokenizer_and_aux_files(dest)
            else:
                src_kind, _ = self._miv_source_capabilities()
                is_transcode = src_kind in (
                    "mxfp4",
                    "nvfp4",
                    "mxfp4_fp8",
                    "nvfp4_fp8",
                    "mxfp4_q8",
                    "nvfp4_q8",
                )
                if is_transcode:
                    assert self.model_dir is not None
                    console.print(
                        f"* Transcoding {src_kind.upper()} -> {mode.value.upper()} with ninfer-metal (zero-tmp)..."
                    )
                    keep_extra = self.config.should_preserve_extra_weights()
                    report = ma.transcode_to_mivfp4(
                        self.model_dir,
                        dest / "model.miv",
                        self.config.model,
                        strip_non_text=not keep_extra,
                    )
                    eff_bpw = float(
                        report.get(
                            "effective_bpw",
                            4.70 if mode == ExportModifiedMode.MIVFP4E else 4.50,
                        )
                    )
                    encoder._populate_miv_model_directory(
                        self.model_dir,
                        dest,
                        tier_label=mode.value,
                        effective_bpw=eff_bpw,
                    )
                    self._copy_tokenizer_and_aux_files(dest)
                    if modified:
                        pack = MivPack(dest / "model.miv")
                        pack.patch_in_place(modified, module_inputs=mod_inputs)
                        manifest_crc = ma.crc32(ma.canonical_json(pack.manifest))
                        report["artifact_sha256"] = ma.sha256_file(dest / "model.miv")
                        report["manifest_crc32"] = f"{manifest_crc:08x}"
                        report["manifest_sha256"] = pack.summary["manifest_sha256"]
                        report["objects"] = [
                            {
                                "id": r["id"],
                                "name": r["name"],
                                "format": r["format"],
                                "bytes": r["object_bytes"],
                                "sha256": r["object_sha256"],
                            }
                            for r in pack.manifest["objects"]
                        ]
                else:
                    keep_extra = self.config.should_preserve_extra_weights()
                    with TemporaryDirectory(dir=dest.parent) as tmp:
                        merged = self.export(
                            tmp,
                            ExportModifiedMode.PRESERVE,
                            keep_lora_active=True,
                            include_vision=keep_extra,
                        )
                        console.print(f"* Encoding {mode.value.upper()} with ninfer-metal...")
                        with _ensure_real_calibration_tokens(encoder, self.tokenizer):
                            report = encoder.quantize_to_mivfp4(
                                merged,
                                dest,
                                source_repo=self.config.model,
                                tier=mode.value,
                                closed_loop=True,
                                preserve_mtp=keep_extra,
                                strip_non_text=not keep_extra,
                                dflash2_dir=self.config.dflash2_dir,
                            )
                        self._copy_tokenizer_and_aux_files(dest)

                actual = MivPack(dest / "model.miv").tier
                if actual != mode:
                    raise ValueError(
                        f"The native encoder produced {actual.value}, expected {mode.value}."
                    )
                pack_json = dest / "model_pack.json"
                if pack_json.is_file():
                    pm = json.loads(pack_json.read_text())
                    pm["tier"] = mode.value
                    pm["quant_format"] = mode.value
                    pack_json.write_text(json.dumps(pm, indent=2, sort_keys=True) + "\n")
                report.update(
                    artifact=str(output.resolve() / "model.miv"),
                    output_path=str(output.resolve()),
                    tier=mode.value,
                )
                ma._conversion_report_path(dest / "model.miv").write_text(
                    json.dumps(report, indent=2, sort_keys=True) + "\n"
                )
        if not keep_lora_active:
            if self.miv is not None:
                exported = MivPack(output / "model.miv")
                exported.names = self.miv.names
                exported.update_bases(modified)
                self.miv, self.model_dir = exported, output
            else:
                for ref in self._all_targets:
                    if ref.weight_path in modified:
                        ref.set(
                            modified[ref.weight_path].merge_to_module(
                                ExportModifiedMode.PRESERVE
                            )[0]
                        )
            self.remove_lora_bypass()
        console.print(
            f"* Exported [bold]{len(modified)}[/] modified modules to [green]{output / 'model.miv'}[/]"
        )

    def _save_model_with_extra_weights(
        self,
        out_path: Path,
        extra_weights: dict[str, mx.array],
    ) -> None:
        """Save model parameters plus untouched extra (e.g. vision) tensors in sharded safetensors."""
        from mlx_lm.utils import make_shards

        weights = dict(tree_flatten(self.model.parameters()))
        weights.update(extra_weights)
        shards = make_shards(weights)
        shards_count = len(shards)
        shard_fmt = (
            "model-{:05d}-of-{:05d}.safetensors"
            if shards_count > 1
            else "model.safetensors"
        )
        total_size = sum(v.nbytes for v in weights.values())
        index_data: dict[str, Any] = {
            "metadata": {"total_size": total_size},
            "weight_map": {},
        }
        for i, shard in enumerate(shards):
            shard_name = shard_fmt.format(i + 1, shards_count)
            mx.save_safetensors(
                str(out_path / shard_name),
                shard,
                metadata={"format": "mlx"},
            )
            for k in shard:
                index_data["weight_map"][k] = shard_name
        index_data["weight_map"] = dict(sorted(index_data["weight_map"].items()))
        with open(out_path / "model.safetensors.index.json", "w", encoding="utf-8") as f:
            json.dump(index_data, f, indent=4)

    def _export_adapter_only(
        self,
        out_path: Path,
        *,
        unrotate: bool = False,
    ) -> Path:
        """Save mlx-lm / ninfer-metal compatible LoRA adapters (with ARA row_scale folded via SVD)."""
        tensors: dict[str, mx.array] = {}
        modified_paths: list[str] = []
        actual_rank = self._lora_rank

        raw_factors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        path_by_obj: dict[str, str] = {}

        for ref in self._all_targets:
            mod = ref.get()
            if isinstance(mod, LoRABypassLinear) and mod.is_modified:
                eff_A, eff_B = mod.effective_lora_matrices(seed=self.config.seed)
                actual_rank = int(eff_A.shape[0])
                modified_paths.append(ref.weight_path)
                if unrotate and self.miv is not None:
                    obj_name = self.miv.names[ref.weight_path]
                    raw_factors[obj_name] = (
                        np.asarray(eff_A.astype(mx.float32), dtype=np.float32),
                        np.asarray(eff_B.astype(mx.float32), dtype=np.float32),
                    )
                    path_by_obj[obj_name] = ref.weight_path
                else:
                    # mlx_lm.tuner.lora.LoRALinear & m5rt expect lora_a (in, r) and lora_b (r, out)
                    tensors[f"{ref.weight_path}.lora_a"] = eff_A.T
                    tensors[f"{ref.weight_path}.lora_b"] = eff_B.T

        if unrotate:
            if self.miv is None or self.miv.basis is None:
                raise ValueError("Unrotated adapter export requires a rotated MIV pack.")
            _, codec, _ = native_tools()
            basis = self.miv.load_rotation_basis()
            inverted = codec.invert_rotated_lora_to_standard(
                raw_factors, basis, self._get_text_config_dict()
            )
            for obj_name, (a_std, b_std) in inverted.items():
                w_path = path_by_obj[obj_name]
                tensors[f"{w_path}.lora_a"] = mx.array(a_std.T, dtype=mx.bfloat16)
                tensors[f"{w_path}.lora_b"] = mx.array(b_std.T, dtype=mx.bfloat16)

        mx.save_safetensors(str(out_path / "adapters.safetensors"), tensors)
        lora_params: dict[str, Any] = {
            "rank": actual_rank,
            "scale": 1.0,
            "dropout": 0.0,
            "keys": modified_paths,
        }
        adapter_cfg: dict[str, Any] = {
            "base_model": self.config.model,
            "fine_tune_type": "lora",
            "num_layers": 0,
            "lora_parameters": lora_params,
        }
        if not unrotate and self.miv is not None and self.miv.basis_sha256:
            adapter_cfg["miv_rotation_basis_sha256"] = self.miv.basis_sha256
            lora_params["miv_rotation_basis_sha256"] = self.miv.basis_sha256

        with open(out_path / "adapter_config.json", "w", encoding="utf-8") as f:
            json.dump(adapter_cfg, f, indent=2)
        size_mb = (out_path / "adapters.safetensors").stat().st_size / (1024**2)
        label = (
            "unrotated standard LoRA"
            if unrotate
            else ("native MIV hot-swap LoRA" if self.miv is not None else "mlx-lm LoRA")
        )
        console.print(
            f"* Exported [bold]{len(modified_paths)}[/] {label} adapters "
            f"([bold]{size_mb:.1f} MB[/]) to [green]{out_path}[/]"
        )
        return out_path

    def verify_exported_model(
        self,
        export_dir: str | Path,
        prompts: list[Prompt],
        *,
        mode: ExportModifiedMode,
        baseline_logprobs: mx.array | None = None,
    ) -> dict[str, float]:
        """Reload an exported checkpoint (or adapter) and measure quantization KL drift & size."""
        from mlx_lm.tuner.utils import load_adapters

        from .scorers import compute_kl_divergence, log_softmax

        exp_path = Path(export_dir).expanduser()
        pre_logits = self.get_logits(prompts, desc="Pre-export logits")
        pre_logprobs = log_softmax(pre_logits)
        mx.eval(pre_logprobs)

        artifact = find_artifact(exp_path)
        if artifact is not None:
            exported = MivPack(artifact)
            reloaded_m = exported.load_model(
                trust_remote_code=self.config.trust_remote_code,
                low_memory=True,
            )
            export_bytes = exported.weight_bytes
        elif mode in ADAPTER_EXPORT_MODES:
            export_bytes = (exp_path / "adapters.safetensors").stat().st_size
            if self.miv is not None:
                reloaded_m = self.miv.load_model(
                    trust_remote_code=self.config.trust_remote_code,
                    low_memory=True,
                )
                _apply_miv_adapter_for_verify(
                    reloaded_m,
                    exp_path,
                    self.miv,
                    self._get_text_config_dict(),
                    unrotated=(mode == ExportModifiedMode.ADAPTER_UNROTATED),
                )
            else:
                assert self.model_dir is not None
                reloaded_m, _ = mlx_load_model(
                    self.model_dir, trust_remote_code=self.config.trust_remote_code
                )
                reloaded_m = load_adapters(reloaded_m, str(exp_path))
        else:
            reloaded_m, _ = mlx_load_model(
                exp_path, trust_remote_code=self.config.trust_remote_code
            )
            export_bytes = sum(f.stat().st_size for f in exp_path.glob("*.safetensors"))

        orig_bytes = (
            sum(f.stat().st_size for f in self.model_dir.glob("*.safetensors"))
            if self.model_dir is not None
            else 0
        )
        if self.miv is not None:
            orig_bytes = self.miv.weight_bytes

        # Compute logits on reloaded model
        rows: list[mx.array] = []
        for p in prompts:
            toks = self.encode_prompt(p)
            ids = mx.array([toks], dtype=mx.int32)
            out = reloaded_m(ids)[0, -1, :].astype(mx.float32)
            mx.eval(out)
            rows.append(out)
        post_logprobs = log_softmax(mx.stack(rows, axis=0))
        mx.eval(post_logprobs)
        del reloaded_m
        mx.clear_cache()

        quant_kl_drift = compute_kl_divergence(post_logprobs, pre_logprobs)
        metrics: dict[str, float] = {
            "orig_gb": orig_bytes / (1024**3),
            "export_gb": export_bytes / (1024**3),
            "delta_gb": (export_bytes - orig_bytes) / (1024**3),
            "quant_kl_drift": quant_kl_drift,
        }
        if baseline_logprobs is not None:
            metrics["kl_vs_baseline_pre"] = compute_kl_divergence(pre_logprobs, baseline_logprobs)
            metrics["kl_vs_baseline_post"] = compute_kl_divergence(post_logprobs, baseline_logprobs)

        console.print(
            f"* Export verification ([cyan]{mode.value}[/]): "
            f"size=[bold]{metrics['export_gb']:.2f} GB[/] "
            f"({metrics['delta_gb']:+.2f} GB vs orig) | "
            f"re-quant KL drift=[bold]{quant_kl_drift:.5f}[/]"
        )
        if baseline_logprobs is not None:
            console.print(
                f"  * KL vs baseline: pre-export=[bold]{metrics['kl_vs_baseline_pre']:.4f}[/] "
                f"-> post-export=[bold]{metrics['kl_vs_baseline_post']:.4f}[/]"
            )
        return metrics

    def _copy_tokenizer_and_aux_files(self, out_path: Path) -> None:
        search_dirs = [d for d in (self.tokenizer_dir, self.model_dir) if d is not None]
        if not search_dirs:
            return
        aux_names = [
            "tokenizer.json",
            "tokenizer_config.json",
            "tokenizer.model",
            "tiktoken.model",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "added_tokens.json",
            "chat_template.jinja",
            "chat_template.json",
            "generation_config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "REVISION",
        ]
        if self.config.processor_parts_only:
            aux_names = [n for n in aux_names if n != "processor_config.json"]
        for name in aux_names:
            for src_dir in search_dirs:
                src = src_dir / name
                if src.is_file():
                    shutil.copy2(src, out_path / name)
                    break


_FALLBACK_CALIBRATION_TEXTS = (
    "Explain how virtual memory, page tables, and TLB shootdowns interact in modern symmetric multiprocessor kernels.",
    "In numerical linear algebra, Householder reflections and Givens rotations preserve Euclidean norms up to machine precision.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])\n",
    "量子力学中的态叠加原理与酉演化保证了孤立系统在希尔伯特空间中的内积守恒，而测量算符则对应厄米算子的本征谱分解。",
    "Photosynthesis converts light energy into chemical energy in chloroplasts via the light-dependent reactions and the Calvin cycle.",
    "SELECT d.name, COUNT(e.id) AS headcount, AVG(e.salary) FROM departments d JOIN employees e ON e.dept_id = d.id GROUP BY d.name ORDER BY headcount DESC;",
)


@contextmanager
def _ensure_real_calibration_tokens(encoder: Any, tokenizer: Any):
    """Supply real tokenized text when NINFER_METAL_ROOT lacks oq_calibration_data.json."""
    enc_file = Path(encoder.__file__).resolve()
    repo_root = enc_file.parents[1]
    cands = (
        repo_root / "miv-app" / "ModelTools" / "Snapshot" / "omlx" / "oq_calibration_data.json",
        repo_root / "omlx" / "oq_calibration_data.json",
        repo_root / "omlx" / "omlx" / "oq_calibration_data.json",
        repo_root / "omlx-extend" / "omlx" / "oq_calibration_data.json",
        enc_file.parent / "oq_calibration_data.json",
    )
    orig_fn = getattr(encoder, "_load_calibration_token_batches", None)
    if orig_fn is None or any(p.is_file() for p in cands) or tokenizer is None:
        yield
        return

    def _tok_batches(
        model_dir: Path,
        vocab_size: int,
        *,
        num_samples: int = 16,
        seq_len: int = 128,
        seed: int = 20261128,
    ) -> np.ndarray:
        flat: list[int] = []
        need = num_samples * seq_len
        for txt in _FALLBACK_CALIBRATION_TEXTS:
            with suppress(Exception):
                ids = list(tokenizer.encode(txt))
                flat.extend(int(i) % vocab_size for i in ids if 0 <= int(i) < vocab_size)
        if len(flat) >= 4:
            while len(flat) < need:
                flat.extend(flat[: need - len(flat)])
            return np.asarray(flat[:need], dtype=np.int32).reshape(num_samples, seq_len)
        return orig_fn(
            model_dir,
            vocab_size,
            num_samples=num_samples,
            seq_len=seq_len,
            seed=seed,
        )

    encoder._load_calibration_token_batches = _tok_batches
    try:
        yield
    finally:
        encoder._load_calibration_token_batches = orig_fn


def _project_standard_lora_to_rotated(
    w_path: str,
    a_rk: np.ndarray,
    b_nr: np.ndarray,
    miv: MivPack,
    text_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Project standard unrotated (A, B) into rotated .miv coordinates (matches miv/src/lora.cpp)."""
    basis = miv.load_rotation_basis()
    if basis is None:
        return a_rk, b_nr
    a = a_rk.astype(np.float64, copy=True)
    b = b_nr.astype(np.float64, copy=True)
    r1 = basis.tensors.get("spinquant.r1")
    r1_64 = r1.astype(np.float64) if r1 is not None else None
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", w_path)
    l_idx = int(m.group(1)) if m is not None else -1
    leaf = w_path.split(".")[-1]
    q_heads = int(text_cfg.get("num_attention_heads") or 1)
    h = int(text_cfg.get("hidden_size") or (r1.shape[0] if r1 is not None else 0))
    head_dim = int(text_cfg.get("head_dim") or (h // max(1, q_heads)))

    if l_idx >= 0 and leaf == "o_proj":
        r2 = basis.tensors.get(f"spinquant.r2.layer.{l_idx}")
        if r2 is not None and a.shape[1] == q_heads * head_dim:
            a_h = a.reshape(a.shape[0], q_heads, head_dim)
            a = np.einsum("rhi,ij->rhj", a_h, r2.astype(np.float64)).reshape(a.shape)
        if r1_64 is not None:
            b = r1_64.T @ b
    elif l_idx >= 0 and leaf == "out_proj" and ".linear_attn." in w_path:
        s_gdn = basis.tensors.get(f"awq.layer.{l_idx}.gdn_out")
        if s_gdn is not None and a.shape[1] % len(s_gdn) == 0:
            tiled = np.tile(s_gdn.astype(np.float64), a.shape[1] // len(s_gdn))
            a = a * tiled[None, :]
        if r1_64 is not None:
            b = r1_64.T @ b
    elif l_idx >= 0 and leaf == "down_proj":
        is_shared = (".shared_expert." in w_path) or (".shared_experts." in w_path)
        awq_k = f"awq.layer.{l_idx}." + ("moe_shared_mlp_down" if is_shared else "mlp_down")
        s_awq = basis.tensors.get(awq_k)
        if s_awq is not None:
            lim = min(a.shape[1], len(s_awq))
            a[:, :lim] *= s_awq[:lim].astype(np.float64)[None, :]
        if r1_64 is not None:
            b = r1_64.T @ b
    return a.astype(np.float32), b.astype(np.float32)


def _apply_miv_adapter_for_verify(
    model: nn.Module,
    adapter_dir: Path,
    miv: MivPack,
    text_cfg: dict[str, Any],
    *,
    unrotated: bool,
) -> None:
    """Attach exported LoRA adapter onto a reloaded MIV model (supports MivLinear & Linear)."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float((cfg.get("lora_parameters") or {}).get("scale", cfg.get("scale", 1.0)))
    tensors = mx.load(str(adapter_dir / "adapters.safetensors"))
    mod_paths = sorted(k[:-7] for k in tensors if k.endswith(".lora_a"))

    updates: list[tuple[str, nn.Module]] = []
    for w_path in mod_paths:
        la = tensors[f"{w_path}.lora_a"]  # (in, r)
        lb = tensors[f"{w_path}.lora_b"]  # (r, out)
        a_rk = np.asarray(la.T.astype(mx.float32), dtype=np.float32)
        b_nr = np.asarray(lb.T.astype(mx.float32), dtype=np.float32) * scale
        if unrotated:
            a_rk, b_nr = _project_standard_lora_to_rotated(w_path, a_rk, b_nr, miv, text_cfg)
        cur: Any = model
        for part in w_path.split("."):
            cur = cur[int(part)] if isinstance(cur, list) and part.isdigit() else getattr(cur, part)
        wrapped = LoRABypassLinear(cur, rank=int(a_rk.shape[0]))
        wrapped.set_lora(mx.array(a_rk), mx.array(b_nr))
        updates.append((w_path, wrapped))

    if updates:
        model.update_modules(tree_unflatten(updates))

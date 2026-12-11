# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read and update ninfer-metal MIVFP4 and MIVFP4E packs using the native codecs."""

from __future__ import annotations

import filecmp
import hashlib
import importlib.util
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from tqdm.auto import tqdm

from .config import MIV_EXPORT_MODES, ExportModifiedMode

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_ARTIFACT_SUFFIXES = (".miv", ".omlxm5")
_IMMUTABLE_TOKENIZER_FILES = frozenset(
    {
        "tokenizer.json",
        "tokenizer.model",
        "tiktoken.model",
        "vocab.json",
        "merges.txt",
    }
)
_MLX_MODEL_TYPE_FALLBACKS = {
    "qwen3_6": "qwen3_5",
    "qwen3_6_text": "qwen3_5_text",
    "qwen3_6_moe": "qwen3_5_moe",
    "qwen3_6_moe_text": "qwen3_5_moe_text",
    "qwen3_8": "qwen3_5",
    "qwen3_8_text": "qwen3_5_text",
    "qwen3_8_moe": "qwen3_5_moe",
    "qwen3_8_moe_text": "qwen3_5_moe_text",
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
}
_DELTA_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def _candidate_roots() -> list[Path]:
    configured = os.environ.get("NINFER_METAL_ROOT")
    if configured:
        return [Path(configured).expanduser()]
    seen: set[Path] = set()
    roots: list[Path] = []
    for base in (Path.cwd().resolve(), Path(__file__).resolve()):
        for parent in (base, *base.parents):
            for name in ("omlx-backend-m5ultra-ninfer", "ninfer-metal"):
                cand = parent / name
                if cand not in seen:
                    seen.add(cand)
                    roots.append(cand)
    return roots


@lru_cache(maxsize=1)
def native_tools_root() -> Path:
    for root in _candidate_roots():
        if all(
            (root / file).is_file()
            for file in (
                "encoder/m5_mivfp4_quantize.py",
                "packer/m5_artifact.py",
                "qlora/miv_loader.py",
            )
        ):
            return root.resolve()
    raise RuntimeError(
        "Set NINFER_METAL_ROOT to the ninfer-metal checkout containing encoder/, packer/ and qlora/."
    )


@lru_cache(maxsize=1)
def native_tools() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Load the optional tools from a trusted checkout, independently of the model path."""
    root = native_tools_root()
    paths = [str(root), str(root / "packer"), str(root / "encoder")]
    sys.path[:0] = paths
    try:
        import m5_artifact
        import m5_mivfp4_quantize
        import qlora

        return m5_artifact, qlora, m5_mivfp4_quantize
    finally:
        for path in paths:
            if path in sys.path:
                sys.path.remove(path)


def ninfer_metal_commit() -> str | None:
    try:
        root = native_tools_root()
    except RuntimeError:
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or None
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def _sibling(directory: Path, name: str) -> Path:
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"Invalid model-pack filename: {name!r}")
    return directory / name


def find_artifact(path: Path) -> Path | None:
    if path.is_file():
        return path if path.suffix.lower() in _ARTIFACT_SUFFIXES else None
    if not path.is_dir():
        return None
    pack_file = path / "model_pack.json"
    pack = json.loads(pack_file.read_text()) if pack_file.is_file() else {}
    name = pack.get("artifact", "model.miv")
    if not isinstance(name, str) or not name.lower().endswith(_ARTIFACT_SUFFIXES):
        return None
    artifact = _sibling(path, name)
    if pack.get("quant_format") in MIV_EXPORT_MODES or pack.get("tier") in MIV_EXPORT_MODES:
        return artifact
    if not artifact.is_file():
        return None
    # A normal MXFP4 or oQ checkpoint may have an independent ninfer cache beside its shards.
    if any(path.glob("model*.safetensors")):
        cfg_file = path / "config.json"
        if not cfg_file.is_file():
            return None
        config = json.loads(cfg_file.read_text())
        if (config.get("quantization") or {}).get("mode") not in MIV_EXPORT_MODES:
            return None
    return artifact


@contextmanager
def staged_pack(output: Path, source_dir: Path | None):
    """Publish verified weights and sidecars atomically, failing fast before encoding."""
    if source_dir is not None and output.resolve() == source_dir.resolve():
        raise FileExistsError(
            f"The MIV output would overwrite the source model: {output}"
        )
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(f"The MIV output path is an existing file: {output}")
        if any(output.iterdir()) and (
            not (output / "model.miv").is_file()
            or any(output.glob("model*.safetensors"))
        ):
            raise FileExistsError(
                f"The existing directory is not a replaceable MIV pack. Choose a separate directory: {output}"
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".heretic-miv-", dir=output.parent) as tmp:
        pack = Path(tmp) / "pack"
        pack.mkdir()
        yield pack
        if not output.exists() or (output.is_dir() and not any(output.iterdir())):
            os.replace(pack, output)
            return
        # Ensure we never clobber an unrelated model's tokenizer when updating a pack across trials.
        for fname in _IMMUTABLE_TOKENIZER_FILES:
            src_f = pack / fname
            dst_f = output / fname
            if src_f.is_file() and dst_f.is_file() and not filecmp.cmp(src_f, dst_f, shallow=False):
                raise FileExistsError(
                    f"The existing MIV pack has a different {fname}. Choose a separate directory: {output}"
                )
        for stale in (
            "miv_rotation_basis.safetensors",
            "model.miv.conversion.json",
            "model.miv.quantization.json",
        ):
            if (output / stale).is_file() and not (pack / stale).is_file():
                (output / stale).unlink()
        for item in sorted(pack.iterdir(), key=lambda p: p.name == "model.miv"):
            if item.is_file():
                os.replace(item, output / item.name)


def _phys_k(obj) -> int:
    ma, _, _ = native_tools()
    if obj.layout == "oq_nax_lane_g64_v2":
        return ma.align_up(int(obj.shape[-1]), 64)
    return int(obj.padded_k)


def _stored_weight(reader, obj):
    """Decode the full physical K, including the tail of the last Hadamard block."""
    _, codec, _ = native_tools()
    planes = reader.load_packed_planes_mlx(obj)
    if obj.format.startswith("direct_"):
        return planes["data"]
    physical = replace(obj, shape=(*obj.shape[:-1], _phys_k(obj)))
    return codec.dequantize_packed_weight_bf16(physical, planes)


def _working_weight(reader, obj):
    _, codec, _ = native_tools()
    weight = _stored_weight(reader, obj)
    if obj.format.startswith("direct_"):
        return weight
    if obj.input_transform == "fwht64":
        weight = codec.fwht64_mlx(weight.astype(mx.float32)).astype(mx.bfloat16)
    return weight[..., : obj.shape[-1]]


class MivLinear(nn.Module):
    """Compact frozen 2D .miv projection (~4.50 bpw) with on-the-fly MLX decode."""

    def __init__(
        self,
        obj: Any,
        planes: dict[str, mx.array],
        out_features: int,
        in_features: int,
        bias: mx.array | None = None,
    ) -> None:
        super().__init__()
        self.obj = obj
        self.planes = planes
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self._phys_k = _phys_k(obj)
        self._phys_obj = replace(obj, shape=(*obj.shape[:-1], self._phys_k))
        if bias is not None:
            self.bias = bias
        self.freeze()

    def dequantize_f32(self) -> mx.array:
        _, codec, _ = native_tools()
        w = codec.dequantize_packed_weight_bf16(self._phys_obj, self.planes).astype(
            mx.float32
        )
        if self.obj.input_transform == "fwht64":
            w = codec.fwht64_mlx(w)
        return w[: self.out_features, : self.in_features]

    def __call__(self, x: mx.array) -> mx.array:
        _, codec, _ = native_tools()
        w = codec.dequantize_packed_weight_bf16(self._phys_obj, self.planes)
        if self.out_features < w.shape[0]:
            w = w[: self.out_features]
        x_in = x.astype(mx.bfloat16)
        if x_in.shape[-1] < self._phys_k:
            x_in = mx.pad(
                x_in,
                [(0, 0)] * (x_in.ndim - 1) + [(0, self._phys_k - x_in.shape[-1])],
            )
        if self.obj.input_transform == "fwht64":
            x_in = codec.fwht64_mlx(x_in)
        y = (x_in @ w.T).astype(x.dtype)
        if "bias" in self and self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y


class MivSwitchLinear(nn.Module):
    """Compact frozen 3D MoE .miv expert projection (~4.50 bpw) using mx.gather_mm."""

    def __init__(
        self,
        obj: Any,
        planes: dict[str, mx.array],
        num_experts: int,
        out_features: int,
        in_features: int,
        bias: mx.array | None = None,
    ) -> None:
        super().__init__()
        self.obj = obj
        self.planes = planes
        self.num_experts = int(num_experts)
        self.output_dims = int(out_features)
        self.input_dims = int(in_features)
        self._phys_k = _phys_k(obj)
        self._phys_obj = replace(obj, shape=(*obj.shape[:-1], self._phys_k))
        if bias is not None:
            self.bias = bias
        self.freeze()

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        _, codec, _ = native_tools()
        w = codec.dequantize_packed_weight_bf16(self._phys_obj, self.planes)
        if self.output_dims < w.shape[1]:
            w = w[:, : self.output_dims, :]
        x_in = x.astype(mx.bfloat16)
        if x_in.shape[-1] < self._phys_k:
            x_in = mx.pad(
                x_in,
                [(0, 0)] * (x_in.ndim - 1) + [(0, self._phys_k - x_in.shape[-1])],
            )
        if self.obj.input_transform == "fwht64":
            x_in = codec.fwht64_mlx(x_in)
        y = mx.gather_mm(
            x_in,
            w.swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        ).astype(x.dtype)
        if "bias" in self and self.bias is not None:
            y = y + mx.expand_dims(self.bias[indices].astype(y.dtype), -2)
        return y


def _resolve_miv_object_name(weight_path: str, objects: dict[str, Any]) -> str:
    clean = weight_path.removesuffix(".weight")
    candidates = [clean]
    if clean.startswith("language_model.model."):
        tail = clean.removeprefix("language_model.model.")
        candidates.extend([f"model.language_model.{tail}", f"model.{tail}", tail])
    elif clean.startswith("model.language_model."):
        tail = clean.removeprefix("model.language_model.")
        candidates.extend([f"language_model.model.{tail}", f"model.{tail}", tail])
    elif clean.startswith("model."):
        tail = clean.removeprefix("model.")
        candidates.extend([f"model.language_model.{tail}", f"language_model.model.{tail}", tail])
    for cand in candidates:
        if cand in objects:
            return cand
        if f"{cand}.weight" in objects:
            return f"{cand}.weight"
    raise KeyError(f"Cannot resolve MLX weight path {weight_path!r} in MIV artifact")


def _should_use_low_memory(manifest: dict[str, Any], low_memory: bool | None) -> bool:
    if low_memory is not None:
        return bool(low_memory)
    ma, _, _ = native_tools()
    est_bf16 = sum(
        2 * ma.product(int(d) for d in rec["shape"])
        for rec in manifest["objects"]
        if not ma._is_mtp_object_name(rec["name"])
        and not ma._is_non_text_tensor_name(rec["name"])
    )
    if hasattr(mx, "metal") and mx.metal.is_available():
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        ws = int(info.get("max_recommended_working_set_size", 0))
        if ws > 0:
            return est_bf16 > int(0.65 * ws)
    return False


def _mlx_compatible_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    from mlx_lm.utils import MODEL_REMAPPING

    cfg = json.loads(json.dumps(raw_config))
    mt = str(cfg.get("model_type") or "")
    if mt in _MLX_MODEL_TYPE_FALLBACKS and mt not in MODEL_REMAPPING:
        cfg["model_type"] = _MLX_MODEL_TYPE_FALLBACKS[mt]
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        tmt = str(tc.get("model_type") or "")
        if tmt in _MLX_MODEL_TYPE_FALLBACKS and tmt not in MODEL_REMAPPING:
            tc["model_type"] = _MLX_MODEL_TYPE_FALLBACKS[tmt]
    return cfg


def _get_module_at_path(root: nn.Module, dotted: str) -> Any:
    cur: Any = root
    for part in dotted.split("."):
        if isinstance(cur, list) and part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur


class MivPack:
    def __init__(self, path: Path, *, verify_payload: bool = False):
        ma, _, _ = native_tools()
        self.path = path
        self.directory = path.parent
        self.config_text = (self.directory / "config.json").read_text()
        self.config = json.loads(self.config_text)
        self.summary, self.manifest = ma.read_artifact(path, verify_payload=verify_payload)
        pack_file = self.directory / "model_pack.json"
        metadata = json.loads(pack_file.read_text()) if pack_file.is_file() else {}
        self.metadata = (
            metadata if metadata.get("artifact", "model.miv") == path.name else {}
        )
        features = self.manifest.get("format_features", {})
        self.formats = {rec["name"]: rec["format"] for rec in self.manifest["objects"]}
        profile = self.manifest["model"].get("source_profile")
        tier = features.get("mivfp4_tier") or profile
        # The transcoder records the MXFP4/NVFP4 source profile in the manifest
        # and the output tier in the pack/config. A standalone file has only its formats.
        if not features.get("mivfp4_tier") and profile not in MIV_EXPORT_MODES:
            formats = set(self.formats.values())
            if formats.intersection(ma._MIVFP4_FORMATS) and not str(profile).startswith(
                "dflash2_"
            ):
                declared = (
                    self.metadata.get("quant_format"),
                    self.metadata.get("tier"),
                    (self.config.get("quantization") or {}).get("mode"),
                )
                tier = next(
                    (label for label in declared if label in MIV_EXPORT_MODES), None
                )
                if tier is None and profile in (
                    "mlx_mxfp4",
                    "compressed_mxfp4",
                    "nvfp4",
                    "oq_affine",
                ):
                    # MoE routers and MLA latent projections are always Q8 even in pure mivfp4;
                    # only promoted backbone projections indicate mivfp4e.
                    always_q8 = ("moe_router", "moe_shared_gate", "mla_q_a", "mla_kv_a")
                    has_promoted_q8 = any(
                        fmt == "oq_affine_q8_g64_bf16_v1"
                        and ma.infer_weight_use(name.removesuffix(".weight")) not in always_q8
                        for name, fmt in self.formats.items()
                    )
                    tier = "mivfp4e" if has_promoted_q8 else "mivfp4"
        if self.summary["container_version"] != 2 or tier not in MIV_EXPORT_MODES:
            raise ValueError(
                f"Expected a MIVFP4 or MIVFP4E v2 model pack, got {tier!r} in {path}"
            )
        self.tier = ExportModifiedMode(tier)
        if (self.config.get("quantization") or {}).get("mode") != self.tier.value:
            # A standalone artifact may be accompanied by the pre-conversion HF config.
            # SpinQuant stores its own rotated head even when the source tied it to the embedding.
            text_config, _ = ma._normalize_model_config(self.config)
            untie = features.get("spinquant_r1") and (
                text_config.get("tie_word_embeddings")
                or "lm_head" in self.formats
                or "lm_head.weight" in self.formats
            )
            for cfg in (self.config, self.config.get("text_config")):
                if isinstance(cfg, dict):
                    cfg.pop("quantization_config", None)
                    cfg.pop("quantization", None)
                    if untie:
                        cfg["tie_word_embeddings"] = False
            self.config["quantization"] = {
                "mode": self.tier.value,
                "group_size": 64,
                "bits": 4,
            }
            self.config_text = json.dumps(self.config, indent=2) + "\n"
        self.basis: Path | None = None
        self.basis_sha256: str | None = features.get("rotation_basis_sha256")
        if features.get("rotation_basis_file") or self.basis_sha256:
            self.basis = _sibling(
                self.directory,
                features.get("rotation_basis_file", "miv_rotation_basis.safetensors"),
            )
            if not self.basis.is_file():
                raise ValueError(f"Missing or mismatched MIV rotation basis: {self.basis}")
            actual_sha = ma.sha256_file(self.basis)
            if self.basis_sha256 and actual_sha != self.basis_sha256:
                raise ValueError(f"Missing or mismatched MIV rotation basis: {self.basis}")
            self.basis_sha256 = actual_sha
        self._loaded_basis: Any = None
        self.names: dict[str, str] = {}

    @property
    def weight_bytes(self) -> int:
        return self.path.stat().st_size + (
            self.basis.stat().st_size if self.basis else 0
        )

    @property
    def auxiliary_object_counts(self) -> dict[str, int]:
        ma, _, _ = native_tools()
        counts: dict[str, int] = {}
        for rec in self.manifest["objects"]:
            name = str(rec["name"])
            if ma._is_non_text_tensor_name(name):
                counts["vision"] = counts.get("vision", 0) + 1
            elif ma._is_mtp_object_name(name):
                counts["mtp"] = counts.get("mtp", 0) + 1
        return counts

    @property
    def effective_bpw(self) -> float:
        if isinstance(self.metadata.get("effective_bpw"), (int, float)):
            return float(self.metadata["effective_bpw"])
        qcfg = self.config.get("quantization") or {}
        if isinstance(qcfg.get("effective_bpw"), (int, float)):
            return float(qcfg["effective_bpw"])
        ma, _, _ = native_tools()
        q_bytes = 0
        q_weights = 0
        for rec in self.manifest["objects"]:
            if str(rec["format"]).startswith("direct_") or ma._is_non_text_tensor_name(
                str(rec["name"])
            ):
                continue
            q_bytes += int(rec["object_bytes"])
            shp = rec["shape"]
            pk = (
                ma.align_up(int(shp[-1]), 64)
                if rec.get("layout") == "oq_nax_lane_g64_v2"
                else int(rec.get("padded_k") or shp[-1])
            )
            q_weights += ma.product(int(d) for d in shp[:-1]) * pk
        return round((q_bytes * 8.0 / float(q_weights)), 2) if q_weights > 0 else 4.50

    def load_rotation_basis(self) -> Any:
        if self.basis is None:
            return None
        if self._loaded_basis is None:
            _, codec, _ = native_tools()
            self._loaded_basis = codec.load_rotation_basis(
                self.basis, expected_sha256=self.basis_sha256
            )
        return self._loaded_basis

    def spinquant_r1(self) -> np.ndarray | None:
        basis = self.load_rotation_basis()
        if basis is None:
            return None
        return basis.tensors.get("spinquant.r1")

    def awq_column_scale(self, weight_path: str, in_features: int) -> mx.array | None:
        basis = self.load_rotation_basis()
        if basis is None:
            return None
        m = _LAYER_IDX_RE.search(weight_path)
        if m is None:
            return None
        layer_idx = int(m.group(1))
        if weight_path.endswith(".mlp.down_proj"):
            sc = basis.tensors.get(f"awq.layer.{layer_idx}.mlp_down")
            if sc is not None and sc.ndim == 1 and len(sc) >= in_features:
                return mx.array(sc[:in_features], dtype=mx.float32)
        elif weight_path.endswith(
            (".mlp.shared_expert.down_proj", ".mlp.shared_experts.down_proj")
        ):
            sc = basis.tensors.get(f"awq.layer.{layer_idx}.moe_shared_mlp_down")
            if sc is not None and sc.ndim == 1 and len(sc) >= in_features:
                return mx.array(sc[:in_features], dtype=mx.float32)
        elif weight_path.endswith(".linear_attn.out_proj"):
            sc = basis.tensors.get(f"awq.layer.{layer_idx}.gdn_out")
            if sc is not None and sc.ndim == 1 and len(sc) > 0 and in_features % len(sc) == 0:
                tiled = np.tile(sc, in_features // len(sc))
                return mx.array(tiled, dtype=mx.float32)
        return None

    def update_bases(self, modified: dict):
        _, codec, _ = native_tools()
        with codec.MivArtifactReader(self.path) as reader:
            for path, wrapper in modified.items():
                obj = reader.objects[self.names[path]]
                if isinstance(wrapper.base, MivLinear):
                    planes = reader.load_packed_planes_mlx(obj)
                    mx.eval(*planes.values())
                    wrapper.base.obj = obj
                    wrapper.base.planes = planes
                else:
                    weight = _working_weight(reader, obj)
                    wrapper.base.weight = weight[
                        : wrapper.out_features, : wrapper.in_features
                    ]
                    mx.eval(wrapper.base.weight)

    def load_model(
        self,
        *,
        trust_remote_code: bool = False,
        low_memory: bool | None = None,
    ):
        from mlx_lm.utils import _get_classes

        ma, codec, _ = native_tools()
        mlx_cfg = _mlx_compatible_config(self.config)
        if (model_file := mlx_cfg.get("model_file")) is not None:
            if not trust_remote_code:
                raise ValueError(
                    f"MIV pack specifies custom model_file={model_file!r}; pass --trust-remote-code to load it."
                )
            spec = importlib.util.spec_from_file_location(
                "custom_miv_model", self.directory / model_file
            )
            if spec is None or spec.loader is None:
                raise ValueError(f"Cannot load custom model_file={model_file!r}")
            arch = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(arch)
            model_class, args_class = arch.Model, arch.ModelArgs
        else:
            model_class, args_class = _get_classes(mlx_cfg)

        use_packed = _should_use_low_memory(self.manifest, low_memory)
        model = model_class(args_class.from_dict(mlx_cfg))
        expected = dict(tree_flatten(model.parameters()))
        weights: dict[str, mx.array] = {}
        object_names: dict[int, str] = {}
        deferred_objs: set[str] = set()

        with codec.MivArtifactReader(self.path) as reader:
            for name, obj in reader.objects.items():
                if ma._is_mtp_object_name(name) or ma._is_non_text_tensor_name(name):
                    continue
                key = (
                    name
                    if obj.format.startswith("direct_") or name.endswith(".weight")
                    else name + ".weight"
                )
                use = ma.infer_weight_use(name.removesuffix(".weight"))
                can_defer = (
                    use_packed
                    and not obj.format.startswith("direct_")
                    and len(obj.shape) in (2, 3)
                    and use not in ("embedding", "mla_kv_b")
                    and not use.startswith("qwen4_")
                    and not name.endswith(".o_a_proj")
                    and not name.endswith(".o_a_proj.weight")
                )
                if can_defer:
                    placeholder = mx.zeros((0,), dtype=mx.bfloat16)
                    weights[key] = placeholder
                    object_names[id(placeholder)] = name
                    deferred_objs.add(name)
                else:
                    weight = _working_weight(reader, obj)
                    mx.eval(weight)
                    weights[key] = weight
                    object_names[id(weight)] = name

            sanitized = (
                model.sanitize(weights.copy())
                if hasattr(model, "sanitize")
                else weights.copy()
            )
            sanitized = _post_sanitize_miv_weights(
                sanitized,
                expected,
                mlx_cfg,
                basis_meta=(self.load_rotation_basis().metadata if self.basis else {}),
            )

            self.names = {
                key.removesuffix(".weight"): object_names[id(value)]
                for key, value in sanitized.items()
                if key.endswith(".weight") and id(value) in object_names
            }

            if use_packed and deferred_objs:
                replacements: list[tuple[str, nn.Module]] = []
                for mod_path, obj_name in list(self.names.items()):
                    if obj_name not in deferred_objs:
                        continue
                    w_key = f"{mod_path}.weight"
                    if w_key not in expected:
                        continue
                    exp_shape = expected[w_key].shape
                    obj = reader.objects[obj_name]
                    planes = reader.load_packed_planes_mlx(obj)
                    mx.eval(*planes.values())
                    b_key = f"{mod_path}.bias"
                    bias_arr = sanitized.get(b_key) if b_key in expected else None
                    sanitized.pop(w_key, None)
                    for p_k, p_v in planes.items():
                        sanitized[f"{mod_path}.planes.{p_k}"] = p_v
                    if len(exp_shape) == 2:
                        replacements.append(
                            (
                                mod_path,
                                MivLinear(
                                    obj,
                                    planes,
                                    out_features=int(exp_shape[0]),
                                    in_features=int(exp_shape[1]),
                                    bias=bias_arr,
                                ),
                            )
                        )
                    elif len(exp_shape) == 3:
                        replacements.append(
                            (
                                mod_path,
                                MivSwitchLinear(
                                    obj,
                                    planes,
                                    num_experts=int(exp_shape[0]),
                                    out_features=int(exp_shape[1]),
                                    in_features=int(exp_shape[2]),
                                    bias=bias_arr,
                                ),
                            )
                        )
                if replacements:
                    model.update_modules(tree_unflatten(replacements))
                expected = dict(tree_flatten(model.parameters()))

        for key, value in list(sanitized.items()):
            if key not in expected or value.shape == expected[key].shape:
                continue
            # The encoder pads the shared FFN channel to 64 across gate/up/down.
            axis = -1 if key.endswith(".down_proj.weight") else -2
            if (
                key.endswith(
                    (".down_proj.weight", ".gate_proj.weight", ".up_proj.weight")
                )
                and value.ndim == expected[key].ndim
                and value.ndim >= 2
            ):
                target = list(expected[key].shape)
                padded = target.copy()
                padded[axis] = ma.align_up(target[axis], 64)
                if tuple(padded) == value.shape:
                    sanitized[key] = value[tuple(slice(d) for d in target)]
        model.load_weights(list(sanitized.items()), strict=True)
        model.eval()
        mx.eval(model.parameters())
        return model

    def patch_in_place(
        self,
        modified: dict,
        *,
        module_inputs: dict[str, np.ndarray] | None = None,
        verify_payload: bool = False,
        max_workers: int | None = None,
    ) -> None:
        """Surgically patch modified objects directly in `self.path` and refresh summary."""
        ma, codec, _ = native_tools()
        summary, manifest = ma.read_artifact(self.path)
        if summary["manifest_sha256"] != self.summary["manifest_sha256"]:
            raise ValueError(f"MIV base changed since import: {self.path}")
        if modified:
            records = {rec["name"]: rec for rec in manifest["objects"]}
            total_elems = sum(
                int(w.out_features) * int(w.in_features) for w in modified.values()
            )
            main_file = getattr(sys.modules.get("__main__"), "__file__", None)
            can_spawn = main_file is None or os.path.isfile(main_file)
            if max_workers is None:
                workers = (
                    min(8, len(modified), os.cpu_count() or 1)
                    if can_spawn and len(modified) >= 4 and total_elems >= 4_000_000
                    else 1
                )
            else:
                workers = (
                    max(1, min(int(max_workers), len(modified))) if can_spawn else 1
                )

            with codec.MivArtifactReader(self.path) as reader, self.path.open("r+b") as out:
                payload = summary["payload_offset"]
                resolved_items: list[tuple[str, Any, str, dict[str, Any], Any]] = []
                for path, wrapper in modified.items():
                    name = (
                        self.names[path]
                        if path in self.names
                        else _resolve_miv_object_name(path, reader.objects)
                    )
                    rec = records[name]
                    obj = reader.objects[name]
                    if (
                        ma.sha256_range(
                            out, payload + rec["object_offset"], rec["object_bytes"]
                        )
                        != rec["object_sha256"]
                    ):
                        raise ValueError(
                            f"MIV base object changed since import: {name}"
                        )
                    resolved_items.append((path, wrapper, name, rec, obj))

                def _write_encoded(
                    name: str, rec: dict[str, Any], buffers: dict[str, np.ndarray]
                ) -> None:
                    for plane in rec["planes"]:
                        data = memoryview(
                            np.ascontiguousarray(buffers[plane["kind"]])
                        ).cast("B")
                        if len(data) != plane["bytes"]:
                            raise ValueError(
                                f"Encoded plane size mismatch: {name}/{plane['kind']}"
                            )
                        out.seek(payload + plane["offset"])
                        out.write(data)
                        plane["crc32"] = f"{ma.crc32(data):08x}"
                        plane["sha256"] = hashlib.sha256(data).hexdigest()
                    rec["object_sha256"] = ma.sha256_range(
                        out, payload + rec["object_offset"], rec["object_bytes"]
                    )

                with tqdm(
                    total=len(resolved_items),
                    desc="Encoding MIV planes",
                    unit="mod",
                    leave=False,
                    disable=len(resolved_items) < 2,
                ) as pbar:
                    if workers > 1:
                        pending: deque[tuple[str, dict[str, Any], Future]] = deque()
                        with ProcessPoolExecutor(
                            max_workers=workers,
                            mp_context=multiprocessing.get_context("spawn"),
                            initializer=_encode_worker_init,
                            initargs=(str(native_tools_root()),),
                        ) as pool:
                            for path, wrapper, name, rec, obj in resolved_items:
                                while len(pending) >= workers + 2:
                                    d_name, d_rec, fut = pending.popleft()
                                    _write_encoded(d_name, d_rec, fut.result())
                                    pbar.update(1)
                                weight = _merge_stored_weight(reader, obj, wrapper)
                                x_act = (
                                    module_inputs.get(path) if module_inputs else None
                                )
                                fut = pool.submit(
                                    _encode_worker_run,
                                    _ObjSpec.from_obj(obj),
                                    weight,
                                    x_act,
                                )
                                del weight
                                pending.append((name, rec, fut))
                            while pending:
                                d_name, d_rec, fut = pending.popleft()
                                _write_encoded(d_name, d_rec, fut.result())
                                pbar.update(1)
                    else:
                        for path, wrapper, name, rec, obj in resolved_items:
                            weight = _merge_stored_weight(reader, obj, wrapper)
                            x_act = module_inputs.get(path) if module_inputs else None
                            buffers = _encode_planes(weight, obj, x_act=x_act)
                            _write_encoded(name, rec, buffers)
                            pbar.update(1)

                # Only fixed-width checksums changed. Offsets, bindings and flags stay exact.
                raw = ma.canonical_json(manifest)
                if len(raw) != summary["manifest_bytes"]:
                    raise ValueError("Patched MIV manifest changed size")
                out.seek(0)
                header = list(ma.HEADER_STRUCT.unpack(out.read(ma.HEADER_BYTES)))
                header[8] = ma.crc32(raw)
                header[9] = ma.crc32(ma.HEADER_STRUCT.pack(*header)[:56])
                out.seek(0)
                out.write(ma.HEADER_STRUCT.pack(*header))
                out.write(raw)
        self.summary, self.manifest = ma.read_artifact(
            self.path, verify_payload=verify_payload
        )

    def write(
        self,
        directory: Path,
        modified: dict,
        *,
        module_inputs: dict[str, np.ndarray] | None = None,
        verify_payload: bool = False,
    ) -> None:
        ma, _, _ = native_tools()
        dest = directory / "model.miv"
        shutil.copyfile(self.path, dest)
        # Re-read the copy so a changed input cannot mix two model revisions.
        summary, _ = ma.read_artifact(dest)
        if summary["manifest_sha256"] != self.summary["manifest_sha256"]:
            raise ValueError(f"MIV base changed since import: {self.path}")

        if self.basis is not None:
            copied = directory / self.basis.name
            shutil.copyfile(self.basis, copied)
            expected = self.manifest["format_features"].get("rotation_basis_sha256")
            if expected and ma.sha256_file(copied) != expected:
                raise ValueError(
                    f"MIV rotation basis changed since import: {self.basis}"
                )
        (directory / "config.json").write_text(self.config_text)
        eff_bpw = self.effective_bpw
        pack = {
            "schema": "ninfer-metal-model-pack-v1",
            "provider_id": "io.ninfer.metal",
            "engine_id": "m5rt",
            **self.metadata,
            "artifact": dest.name,
            "tier": self.tier.value,
            "quant_format": self.tier.value,
            "effective_bpw": eff_bpw,
        }
        (directory / "model_pack.json").write_text(json.dumps(pack, indent=2) + "\n")

        if modified or verify_payload:
            dest_pack = MivPack(dest, verify_payload=False)
            dest_pack.names = dict(self.names)
            dest_pack.patch_in_place(
                modified,
                module_inputs=module_inputs,
                verify_payload=verify_payload,
            )


def _post_sanitize_miv_weights(
    sanitized: dict[str, mx.array],
    expected: dict[str, mx.array],
    mlx_cfg: dict[str, Any],
    *,
    basis_meta: dict[str, str],
) -> dict[str, mx.array]:
    """Repair architecture-specific sanitize gaps when loading pre-stacked .miv weights."""
    out: dict[str, mx.array] = {}
    for k, v in sanitized.items():
        # deepseek_v41 expects `.mlp.experts.switch_mlp.` while .miv stores `.mlp.switch_mlp.`
        if k not in expected and ".mlp.switch_mlp." in k:
            alt = k.replace(".mlp.switch_mlp.", ".mlp.experts.switch_mlp.")
            if alt in expected:
                k = alt
        # Drop auxiliary .miv tensors unused by the MLX text decoder (e.g. engram, rotary inv_freq, tied lm_head)
        if k not in expected and (
            ".engram." in k
            or k.endswith((".gate.bias_vl", "rotary_emb.inv_freq"))
            or (k == "lm_head.weight" and "lm_head.weight" not in expected)
        ):
            continue
        if (
            k in expected
            and k.endswith(".o_a_proj.weight")
            and v.ndim == 2
            and expected[k].ndim == 3
        ):
            v = v.reshape(expected[k].shape)
        out[k] = v

    # qwen3_next.Model.sanitize returns early before transposing conv1d & adding +1.0 norm offset
    # because .miv already stacked `.experts.{e}.` into `.switch_mlp.`.
    transposed_conv = False
    for k, v in list(out.items()):
        if (
            "conv1d.weight" in k
            and k in expected
            and v.ndim == 3
            and expected[k].ndim == 3
            and v.shape[-1] != 1
            and expected[k].shape[-1] == 1
        ):
            out[k] = v.moveaxis(2, 1)
            transposed_conv = True

    mtype = str(
        (mlx_cfg.get("text_config") or {}).get("model_type")
        or mlx_cfg.get("model_type")
        or ""
    ).lower()
    has_any_conv = any("conv1d.weight" in k for k in out)
    basis_norm_off = float(basis_meta.get("norm_offset", "0.0") or 0.0)
    needs_norm_shift = transposed_conv or (
        not has_any_conv
        and basis_norm_off == 1.0
        and mtype.startswith(("qwen3_5", "qwen3_next"))
    )
    if needs_norm_shift:
        for k, v in list(out.items()):
            if v.ndim == 1 and any(k.endswith(sfx) for sfx in _DELTA_NORM_SUFFIXES):
                out[k] = v + 1.0

    return out


def _merge_stored_weight(reader, obj, wrapper):
    _, codec, _ = native_tools()
    base = _stored_weight(reader, obj).astype(mx.float32)
    n, k = base.shape
    # Heretic's A sees the logical activation. Rotate just A into the same
    # storage basis as the original matrix, preserving padded tail components.
    a = mx.pad(
        wrapper.lora_A.astype(mx.float32), ((0, 0), (0, k - wrapper.in_features))
    )
    b = mx.pad(
        wrapper.lora_B.astype(mx.float32), ((0, n - wrapper.out_features), (0, 0))
    )
    if obj.input_transform == "fwht64":
        a = codec.fwht64_mlx(a)
    weight = base + b @ a
    if wrapper.row_scale is not None:
        scale = mx.pad(
            wrapper.row_scale.astype(mx.float32),
            (0, n - wrapper.out_features),
            constant_values=1,
        )
        weight = weight * scale[:, None]
    return np.asarray(weight)


@dataclass(frozen=True)
class _ObjSpec:
    name: str
    format: str
    layout: str
    shape: tuple[int, ...]
    padded_k: int
    input_transform: str

    @classmethod
    def from_obj(cls, obj: Any) -> _ObjSpec:
        return cls(
            name=str(obj.name),
            format=str(obj.format),
            layout=str(obj.layout),
            shape=tuple(int(d) for d in obj.shape),
            padded_k=int(obj.padded_k),
            input_transform=str(obj.input_transform),
        )


def _encode_worker_init(tools_root: str) -> None:
    os.environ["NINFER_METAL_ROOT"] = tools_root
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _encode_worker_run(
    spec: _ObjSpec, weight: np.ndarray, x_act: np.ndarray | None
) -> dict[str, np.ndarray]:
    return _encode_planes(weight, spec, x_act=x_act)


def _rotate_calibration_inputs(
    x_act: np.ndarray | None,
    obj: Any,
    phys_k: int,
) -> np.ndarray | None:
    if x_act is None or x_act.ndim != 2 or x_act.shape[0] == 0:
        return None
    ma, _, _ = native_tools()
    t_rows = min(int(x_act.shape[0]), 512)
    if int(x_act.shape[0]) > t_rows:
        idx = np.linspace(0, int(x_act.shape[0]) - 1, t_rows, dtype=np.int64)
        x_sub = x_act[idx]
    else:
        x_sub = x_act
    kc = min(int(obj.shape[-1]), int(x_sub.shape[1]), phys_k)
    x_rot = np.zeros((t_rows, phys_k), dtype=np.float32)
    x_rot[:, :kc] = np.asarray(x_sub[:, :kc], dtype=np.float32)
    if obj.input_transform == "fwht64":
        ma.fwht64_f32_inplace(x_rot)
    return x_rot


def _encode_planes(
    weight: np.ndarray,
    obj: Any,
    *,
    x_act: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    ma, _, encoder = native_tools()
    fmt = obj.format
    if fmt.startswith("direct_"):
        if fmt == "direct_bf16_v1":
            return {"data": ma._float32_to_bf16_u16(weight)}
        return {
            "data": weight.astype({"direct_f16_v1": "<f2", "direct_f32_v1": "<f4"}[fmt])
        }

    pk = _phys_k(obj)
    x_rot = _rotate_calibration_inputs(x_act, obj, pk) if len(obj.shape) == 2 else None

    if fmt in ma._MIVFP4_FORMATS:
        cb = "gauss" if "gauss" in fmt else "e2m1"
        if x_rot is not None:
            rows = int(weight.shape[0])
            codes = np.empty((rows, pk), dtype=np.uint8)
            scales = np.empty((rows, pk // 64), dtype=np.uint32)
            for r0 in range(0, rows, 16384):
                r1 = min(rows, r0 + 16384)
                w_c = np.ascontiguousarray(weight[r0:r1], dtype=np.float32)
                c_c, m_c, _, _ = encoder.gptq_mivfp4_quantize_2d(
                    w_c, None, x_rot_f32=x_rot, codebook=cb
                )
                c_c, m_c, _, _ = encoder.macaq_simulated_a8_refine_2d(
                    w_c, c_c, m_c, x_rot, codebook=cb, passes=2
                )
                codes[r0:r1] = c_c
                scales[r0:r1] = m_c
        else:
            codes, scales, _, _ = ma.quantize_mivfp4_f32(weight, codebook=fmt)
        return dict(
            ma._pack_mivfp4_planes(codes, scales, obj.shape, obj.padded_k, obj.layout)
        )

    if not fmt.startswith("oq_affine_q"):
        raise ValueError(f"Unsupported modified MIV projection {obj.name}: {fmt}")
    parts = fmt.split("_")
    bits = int(parts[2][1:])
    gs = int(parts[3][1:])
    if x_rot is not None and gs == 64:
        h_diag = np.mean(x_rot * x_rot, axis=0, dtype=np.float32)
        codes, scales, biases, _ = ma.quantize_affine_oqe(weight, bits, gs, h_diag)
    else:
        codes, scales, biases, _, _ = ma.quantize_oq_affine_f32(weight, bits, gs)

    if obj.layout in ("oq_rowsplit_k128_v1", "oq_expert_rowsplit_k128_v1"):
        planes = dict(
            ma._pack_rowsplit_affine_planes_from_codes(codes, bits, obj.padded_k)
        )
        return {**planes, "scale": scales, "bias": biases}
    if obj.layout not in ("oq_nax_lane_g64_v2", "oq_nax_tiled_g64_v1") or gs != 64:
        raise ValueError(f"Unsupported modified MIV layout {obj.name}: {obj.layout}")
    n = obj.shape[0]
    bn = 32 if n >= 65536 else 16
    pad = ma.align_up(n, bn) - n
    planes = dict(
        ma._pack_nax_affine_code_tiles(
            np.pad(codes, ((0, pad), (0, 0))), bits, bn, "lane" in obj.layout
        )
    )
    sb = scales.astype(np.uint32) | (biases.astype(np.uint32) << 16)
    planes["nax_sb"] = np.pad(sb.T, ((0, 0), (0, pad)))
    return planes

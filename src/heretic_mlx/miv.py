# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read and update ninfer-metal MIVFP4 and MIVFP4E packs using the native codecs."""

from __future__ import annotations

import filecmp
import hashlib
import json
import os
import shutil
import sys
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from .config import MIV_EXPORT_MODES, ExportModifiedMode


@lru_cache(maxsize=1)
def native_tools() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Load the optional tools from a trusted checkout, independently of the model path."""
    configured = os.environ.get("NINFER_METAL_ROOT")
    roots = (
        [Path(configured).expanduser()]
        if configured
        else [
            parent / name
            for parent in Path(__file__).resolve().parents
            for name in ("omlx-backend-m5ultra-ninfer", "ninfer-metal")
        ]
    )
    for root in roots:
        if all(
            (root / file).is_file()
            for file in (
                "encoder/m5_mivfp4_quantize.py",
                "packer/m5_artifact.py",
                "qlora/miv_loader.py",
            )
        ):
            paths = [str(root / folder) for folder in ("packer", "qlora", "encoder")]
            sys.path[:0] = paths
            try:
                import m5_artifact
                import m5_mivfp4_quantize
                import miv_loader

                return m5_artifact, miv_loader, m5_mivfp4_quantize
            finally:
                for path in paths:
                    sys.path.remove(path)
    raise RuntimeError(
        "Set NINFER_METAL_ROOT to the ninfer-metal checkout containing encoder/, packer/ and qlora/."
    )


def _sibling(directory: Path, name: str) -> Path:
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"Invalid model-pack filename: {name!r}")
    return directory / name


def find_artifact(path: Path) -> Path | None:
    if path.is_file():
        return path if path.suffix.lower() == ".miv" else None
    pack_file = path / "model_pack.json"
    pack = json.loads(pack_file.read_text()) if pack_file.is_file() else {}
    name = pack.get("artifact", "model.miv")
    if not isinstance(name, str) or not name.lower().endswith(".miv"):
        return None
    artifact = _sibling(path, name)
    if pack.get("quant_format") in MIV_EXPORT_MODES:
        return artifact
    if not artifact.is_file():
        return None
    # A normal MXFP4 or oQ checkpoint may have an independent ninfer cache beside its shards.
    if any(path.glob("model*.safetensors")):
        config = json.loads((path / "config.json").read_text())
        if (config.get("quantization") or {}).get("mode") not in MIV_EXPORT_MODES:
            return None
    return artifact


@contextmanager
def staged_pack(output: Path, source_dir: Path | None):
    """Publish the verified weights and matching sidecars together."""
    if source_dir is not None and output.resolve() == source_dir.resolve():
        raise FileExistsError(
            f"The MIV output would overwrite the source model: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".heretic-miv-", dir=output.parent) as tmp:
        pack = Path(tmp) / "pack"
        pack.mkdir()
        yield pack
        if not output.exists() or (output.is_dir() and not any(output.iterdir())):
            os.replace(pack, output)
            return
        # A later trial can replace the weights of an existing export atomically.
        # A different basis or tokenizer needs a separate pack directory.
        assets = [p for p in pack.iterdir() if p.name != "model.miv"]
        if (
            not (output / "model.miv").is_file()
            or any(
                not (output / p.name).is_file()
                or not filecmp.cmp(p, output / p.name, shallow=False)
                for p in assets
            )
            or (
                (output / "model.miv.conversion.json").exists()
                and not (pack / "model.miv.conversion.json").exists()
            )
        ):
            raise FileExistsError(
                f"The existing MIV pack has different assets. Choose a separate directory: {output}"
            )
        os.replace(pack / "model.miv", output / "model.miv")


def _stored_weight(reader, obj):
    """Decode the full physical K, including the tail of the last Hadamard block."""
    _, codec, _ = native_tools()
    planes = reader.load_packed_planes_mlx(obj)
    if obj.format.startswith("direct_"):
        return planes["data"]
    physical = replace(obj, shape=(*obj.shape[:-1], obj.padded_k))
    return codec.dequantize_packed_weight_bf16(physical, planes)


def _working_weight(reader, obj):
    _, codec, _ = native_tools()
    weight = _stored_weight(reader, obj)
    if obj.format.startswith("direct_"):
        return weight
    if obj.input_transform == "fwht64":
        weight = codec.fwht64_mlx(weight.astype(mx.float32)).astype(mx.bfloat16)
    return weight[..., : obj.shape[-1]]


class MivPack:
    def __init__(self, path: Path):
        ma, _, _ = native_tools()
        self.path = path
        self.directory = path.parent
        self.config_text = (self.directory / "config.json").read_text()
        self.config = json.loads(self.config_text)
        self.summary, self.manifest = ma.read_artifact(path, verify_payload=True)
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
                    tier = (
                        "mivfp4e" if "oq_affine_q8_g64_bf16_v1" in formats else "mivfp4"
                    )
        if self.summary["container_version"] != 2 or tier not in MIV_EXPORT_MODES:
            raise ValueError(
                f"Expected a MIVFP4 or MIVFP4E v2 model pack, got {tier!r} in {path}"
            )
        self.tier = ExportModifiedMode(tier)
        if (self.config.get("quantization") or {}).get("mode") != self.tier.value:
            # A standalone artifact may be accompanied by the pre-conversion HF config.
            # SpinQuant stores its own rotated head even when the source tied it to the embedding.
            text_config, _ = ma._normalize_model_config(self.config)
            untie = features.get("spinquant_r1") and text_config.get(
                "tie_word_embeddings"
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
        self.basis = None
        if features.get("rotation_basis_file") or features.get("rotation_basis_sha256"):
            self.basis = _sibling(
                self.directory,
                features.get("rotation_basis_file", "miv_rotation_basis.safetensors"),
            )
            expected = features.get("rotation_basis_sha256")
            if not self.basis.is_file() or (
                expected and ma.sha256_file(self.basis) != expected
            ):
                raise ValueError(
                    f"Missing or mismatched MIV rotation basis: {self.basis}"
                )
        self.names: dict[str, str] = {}

    @property
    def weight_bytes(self) -> int:
        return self.path.stat().st_size + (
            self.basis.stat().st_size if self.basis else 0
        )

    def update_bases(self, modified):
        _, codec, _ = native_tools()
        with codec.MivArtifactReader(self.path) as reader:
            for path, wrapper in modified.items():
                weight = _working_weight(reader, reader.objects[self.names[path]])
                wrapper.base.weight = weight[
                    : wrapper.out_features, : wrapper.in_features
                ]
                mx.eval(wrapper.base.weight)

    def load_model(self):
        from mlx_lm.utils import _get_classes

        ma, codec, _ = native_tools()
        if self.config.get("model_file"):
            raise ValueError(
                "MIV import requires an architecture registered in mlx-lm."
            )
        model_class, args_class = _get_classes(self.config)
        model = model_class(args_class.from_dict(self.config))
        expected = dict(tree_flatten(model.parameters()))
        weights = {}
        object_names = {}
        with codec.MivArtifactReader(self.path) as reader:
            for name, obj in reader.objects.items():
                if ma._is_mtp_object_name(name) or ma._is_non_text_tensor_name(name):
                    continue
                weight = _working_weight(reader, obj)
                # Direct tensors already carry their HF parameter name (including biases).
                key = (
                    name
                    if obj.format.startswith("direct_") or name.endswith(".weight")
                    else name + ".weight"
                )
                mx.eval(weight)
                weights[key] = weight
                object_names[id(weight)] = name

        # Let the installed architecture handle its own key renaming, GDN convolution
        # order and norm offsets. Only identity-preserving projections can be patched.
        sanitized = (
            model.sanitize(weights.copy())
            if hasattr(model, "sanitize")
            else weights.copy()
        )
        self.names = {
            key.removesuffix(".weight"): object_names[id(value)]
            for key, value in sanitized.items()
            if key.endswith(".weight") and id(value) in object_names
        }
        for key, value in sanitized.items():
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

    def write(self, directory: Path, modified: dict):
        ma, codec, _ = native_tools()
        dest = directory / "model.miv"
        shutil.copyfile(self.path, dest)
        # Re-read the copy so a changed input cannot mix two model revisions.
        summary, manifest = ma.read_artifact(dest)
        if summary["manifest_sha256"] != self.summary["manifest_sha256"]:
            raise ValueError(f"MIV base changed since import: {self.path}")
        if modified:
            records = {rec["name"]: rec for rec in manifest["objects"]}
            with codec.MivArtifactReader(dest) as reader, dest.open("r+b") as out:
                payload = summary["payload_offset"]
                for path, wrapper in modified.items():
                    name = self.names[path]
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
                    weight = _merge_stored_weight(reader, obj, wrapper)
                    buffers = _encode_planes(weight, obj)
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
        ma.read_artifact(dest, verify_payload=True)
        if self.basis is not None:
            copied = directory / self.basis.name
            shutil.copyfile(self.basis, copied)
            expected = manifest["format_features"].get("rotation_basis_sha256")
            if expected and ma.sha256_file(copied) != expected:
                raise ValueError(
                    f"MIV rotation basis changed since import: {self.basis}"
                )
        (directory / "config.json").write_text(self.config_text)
        pack = {
            "schema": "ninfer-metal-model-pack-v1",
            "provider_id": "io.ninfer.metal",
            "engine_id": "m5rt",
            **self.metadata,
            "artifact": dest.name,
            "quant_format": self.tier.value,
        }
        (directory / "model_pack.json").write_text(json.dumps(pack, indent=2) + "\n")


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


def _encode_planes(weight: np.ndarray, obj) -> dict[str, np.ndarray]:
    ma, _, _ = native_tools()
    fmt = obj.format
    if fmt.startswith("direct_"):
        if fmt == "direct_bf16_v1":
            return {"data": ma._float32_to_bf16_u16(weight)}
        return {
            "data": weight.astype({"direct_f16_v1": "<f2", "direct_f32_v1": "<f4"}[fmt])
        }
    if fmt in ma._MIVFP4_FORMATS:
        codes, scales, _, _ = ma.quantize_mivfp4_f32(weight, codebook=fmt)
        return dict(
            ma._pack_mivfp4_planes(codes, scales, obj.shape, obj.padded_k, obj.layout)
        )
    if fmt not in ("oq_affine_q8_g64_bf16_v1", "oq_affine_q4_g64_bf16_v1"):
        raise ValueError(f"Unsupported modified MIV projection {obj.name}: {fmt}")
    bits = int(fmt.split("_")[2][1:])
    codes, scales, biases, _, _ = ma.quantize_oq_affine_f32(weight, bits, 64)
    if obj.layout == "oq_rowsplit_k128_v1":
        planes = dict(
            ma._pack_rowsplit_affine_planes_from_codes(codes, bits, obj.padded_k)
        )
        return {**planes, "scale": scales, "bias": biases}
    if obj.layout != "oq_nax_lane_g64_v2":
        raise ValueError(f"Unsupported modified MIV layout {obj.name}: {obj.layout}")
    n = obj.shape[0]
    bn = 32 if n >= 65536 else 16
    pad = ma.align_up(n, bn) - n
    planes = dict(
        ma._pack_nax_affine_code_tiles(
            np.pad(codes, ((0, pad), (0, 0))), bits, bn, True
        )
    )
    sb = scales.astype(np.uint32) | (biases.astype(np.uint32) << 16)
    planes["nax_sb"] = np.pad(sb.T, ((0, 0), (0, pad)))
    return planes

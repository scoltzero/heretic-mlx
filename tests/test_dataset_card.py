# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline unit tests for dataset validation, model-card datasets metadata, and release metadata."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

import heretic_mlx
from heretic_mlx.config import (
    DatasetSpec,
    HereticMLXConfig,
    _is_public_dataset,
    collect_public_hf_datasets,
    is_dataset_spec_reproducible,
    is_hf_path,
    iter_single_datasets,
)
from heretic_mlx.reproduce import compute_file_sha256
from heretic_mlx.upload import build_model_card

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _reset_dataset_cache():
    _is_public_dataset.cache_clear()
    yield
    _is_public_dataset.cache_clear()


def _mock_dataset_info(monkeypatch, *, private: bool = False, error: Exception | None = None):
    """Replace huggingface_hub.dataset_info with an offline stub; returns the call log."""
    calls: list[str] = []

    def fake(dataset_id: str, *args, **kwargs):
        calls.append(dataset_id)
        if error is not None:
            raise error
        return SimpleNamespace(private=private)

    monkeypatch.setattr(huggingface_hub, "dataset_info", fake)
    return calls


# ---------------------------------------------------------------------------
# 1. is_hf_path
# ---------------------------------------------------------------------------


def test_is_hf_path_accepts_repo_ids():
    assert is_hf_path("mlabonne/harmless_alpaca") is True


def test_is_hf_path_rejects_local_paths(tmp_path):
    local_file = tmp_path / "prompts.txt"
    local_file.write_text("a\n")
    assert is_hf_path(str(local_file)) is False
    assert is_hf_path(str(tmp_path)) is False


def test_is_hf_path_rejects_invalid_ids():
    assert is_hf_path("a/b/c") is False
    assert is_hf_path("") is False


# ---------------------------------------------------------------------------
# 2. _is_public_dataset
# ---------------------------------------------------------------------------


def test_is_public_dataset_public(monkeypatch):
    _mock_dataset_info(monkeypatch, private=False)
    assert _is_public_dataset("org/pub") is True


def test_is_public_dataset_private(monkeypatch):
    _mock_dataset_info(monkeypatch, private=True)
    assert _is_public_dataset("org/secret") is False


def test_is_public_dataset_error(monkeypatch):
    _mock_dataset_info(monkeypatch, error=RuntimeError("offline"))
    assert _is_public_dataset("org/pub") is False


def test_is_public_dataset_local_path(monkeypatch):
    _mock_dataset_info(monkeypatch, private=False)
    assert _is_public_dataset("./local/dataset") is False


def test_is_public_dataset_is_cached(monkeypatch):
    calls = _mock_dataset_info(monkeypatch, private=False)
    assert _is_public_dataset("org/pub") is True
    assert _is_public_dataset("org/pub") is True
    assert calls == ["org/pub"]
    _is_public_dataset.cache_clear()
    assert _is_public_dataset("org/pub") is True
    assert calls == ["org/pub", "org/pub"]


# ---------------------------------------------------------------------------
# 3. iter_single_datasets & is_dataset_spec_reproducible
# ---------------------------------------------------------------------------


def test_iter_single_datasets_single_and_list():
    spec = DatasetSpec(dataset="org/a")
    assert list(iter_single_datasets(spec)) == [spec]
    specs = [DatasetSpec(dataset="org/a"), DatasetSpec(dataset="org/b")]
    assert list(iter_single_datasets(specs)) == specs


def test_is_dataset_spec_reproducible(monkeypatch):
    _mock_dataset_info(monkeypatch, private=False)
    assert is_dataset_spec_reproducible(DatasetSpec(dataset="org/a", commit="abc")) is True
    assert is_dataset_spec_reproducible([DatasetSpec(dataset="org/a", commit="abc")]) is True


def test_is_dataset_spec_reproducible_missing_commit(monkeypatch):
    _mock_dataset_info(monkeypatch, private=False)
    assert is_dataset_spec_reproducible(DatasetSpec(dataset="org/a")) is False


def test_is_dataset_spec_reproducible_private(monkeypatch):
    _mock_dataset_info(monkeypatch, private=True)
    assert is_dataset_spec_reproducible(DatasetSpec(dataset="org/a", commit="abc")) is False


def test_is_dataset_spec_reproducible_local(tmp_path):
    local = tmp_path / "ds"
    local.mkdir()
    assert is_dataset_spec_reproducible(DatasetSpec(dataset=str(local), commit="abc")) is False


def test_is_dataset_spec_reproducible_empty():
    assert is_dataset_spec_reproducible([]) is False


# ---------------------------------------------------------------------------
# 4. collect_public_hf_datasets
# ---------------------------------------------------------------------------


def test_collect_public_hf_datasets_dedups_in_order(monkeypatch):
    _mock_dataset_info(monkeypatch, private=False)
    specs = [
        DatasetSpec(dataset="org/b", commit="2"),
        DatasetSpec(dataset="org/a", commit="1"),
        DatasetSpec(dataset="org/b", commit="3"),
    ]
    assert collect_public_hf_datasets(specs) == ["org/b", "org/a"]


def test_collect_public_hf_datasets_skips_local(tmp_path):
    local = tmp_path / "prompts.txt"
    local.write_text("x\n")
    assert collect_public_hf_datasets([DatasetSpec(dataset=str(local))]) == []


def test_collect_public_hf_datasets_skips_private(monkeypatch):
    _mock_dataset_info(monkeypatch, private=True)
    assert collect_public_hf_datasets([DatasetSpec(dataset="org/a", commit="1")]) == []


def test_collect_public_hf_datasets_require_reproducible(monkeypatch):
    _mock_dataset_info(monkeypatch, private=False)
    specs = [
        DatasetSpec(dataset="org/a", commit="1"),
        DatasetSpec(dataset="org/b"),
    ]
    assert collect_public_hf_datasets(specs) == ["org/a", "org/b"]
    assert collect_public_hf_datasets(specs, require_reproducible=True) == ["org/a"]


# ---------------------------------------------------------------------------
# 5. build_model_card
# ---------------------------------------------------------------------------


def _card_config() -> HereticMLXConfig:
    return HereticMLXConfig(model="org/model")


def test_build_model_card_includes_public_datasets(monkeypatch):
    _mock_dataset_info(monkeypatch, private=False)
    card = build_model_card(
        config=_card_config(),
        modifier_name="ARA",
        scores=[],
        parameters={},
        dataset_specs=[
            DatasetSpec(dataset="mlabonne/harmless_alpaca", commit="abc"),
            DatasetSpec(dataset="mlabonne/harmful_behaviors", commit="def"),
        ],
    )
    assert card.data.datasets == ["mlabonne/harmless_alpaca", "mlabonne/harmful_behaviors"]


def test_build_model_card_default_specs_from_config(monkeypatch):
    _mock_dataset_info(monkeypatch, private=False)
    card = build_model_card(
        config=_card_config(),
        modifier_name="ARA",
        scores=[],
        parameters={},
    )
    # Default ARA good/bad prompts + eval refusal/kl prompts, deduplicated in order.
    assert card.data.datasets == ["mlabonne/harmless_alpaca", "mlabonne/harmful_behaviors"]


def test_build_model_card_local_datasets_omitted(tmp_path):
    local = tmp_path / "prompts.txt"
    local.write_text("x\n")
    card = build_model_card(
        config=_card_config(),
        modifier_name="ARA",
        scores=[],
        parameters={},
        dataset_specs=[DatasetSpec(dataset=str(local))],
    )
    assert card.data.datasets is None


def test_build_model_card_private_datasets_omitted(monkeypatch):
    _mock_dataset_info(monkeypatch, private=True)
    card = build_model_card(
        config=_card_config(),
        modifier_name="ARA",
        scores=[],
        parameters={},
        dataset_specs=[DatasetSpec(dataset="org/a", commit="1")],
    )
    assert card.data.datasets is None


def test_build_model_card_network_error_degrades(monkeypatch):
    _mock_dataset_info(monkeypatch, error=RuntimeError("offline"))
    card = build_model_card(
        config=_card_config(),
        modifier_name="ARA",
        scores=[],
        parameters={},
        dataset_specs=[DatasetSpec(dataset="org/a", commit="1")],
    )
    assert card.data.datasets is None


# ---------------------------------------------------------------------------
# 6. compute_file_sha256
# ---------------------------------------------------------------------------


def test_compute_file_sha256(tmp_path):
    data = b"heretic-mlx reproducibility\n" * 4096
    target = tmp_path / "blob.bin"
    target.write_bytes(data)
    assert compute_file_sha256(target) == hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 7. Release metadata consistency
# ---------------------------------------------------------------------------


def test_release_metadata():
    assert heretic_mlx.__version__ == "2.2.0"
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "2.2.0"
    assert pyproject["project"]["requires-python"] == ">=3.11"
    upstream = json.loads((REPO_ROOT / "UPSTREAM.json").read_text(encoding="utf-8"))
    assert upstream["upstream_repo"] == "Vinay-Umrethe/heretic"
    assert upstream["synced_commit_short"] == "0abca19"

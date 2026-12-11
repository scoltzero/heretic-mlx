# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hugging Face Hub upload & Model Card generator for heretic-mlx."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, ModelCard, ModelCardData
from rich.console import Console

from .config import (
    MIV_EXPORT_MODES,
    DatasetSpecOrList,
    HereticMLXConfig,
    ModifierKind,
    collect_public_hf_datasets,
    is_hf_path,
)
from .miv import find_artifact

console = Console()


def _display_name(model_spec: str) -> str:
    p = Path(model_spec)
    if p.suffix.lower() in (".miv", ".omlxm5") and p.parent.name:
        return p.parent.name
    return p.name or "model"


def build_model_card(
    *,
    config: HereticMLXConfig,
    modifier_name: str,
    scores: list[dict[str, Any]],
    parameters: dict[str, Any],
    export_dir: Path | None = None,
    dataset_specs: Iterable[DatasetSpecOrList] | None = None,
) -> ModelCard:
    base_model = config.model
    art = find_artifact(export_dir) if export_dir is not None else None
    is_miv = art is not None or config.export_modified_mode in MIV_EXPORT_MODES
    extra_tags = ["ninfer-metal", "miv"] if is_miv else ["mlx"]
    tags = list(dict.fromkeys([*config.upload_tags, "heretic", *extra_tags]))

    if dataset_specs is None:
        mod_cfg = config.ara if config.modifier == ModifierKind.ARA else config.abliteration
        dataset_specs = [
            mod_cfg.good_prompts,
            mod_cfg.bad_prompts,
            config.eval.refusal_prompts,
            config.eval.kl_prompts,
        ]
    datasets = collect_public_hf_datasets(dataset_specs)

    card_data = ModelCardData(
        base_model=base_model if is_hf_path(base_model) else None,
        tags=tags,
        **({"datasets": datasets} if datasets else {}),
    )

    runtime_label = "ninfer-metal MIV" if is_miv else "MLX"
    lines: list[str] = [
        f"# {_display_name(base_model)} ({config.modified_model_type}, {runtime_label})",
        "",
        (
            f"This model is a **{config.modified_model_type}** {runtime_label} variant of `{base_model}`, "
            f"created with **heretic-mlx** using **{modifier_name}** "
            f"(export mode: `{config.export_modified_mode.value}`)."
        ),
        "",
        "## Metrics",
        "",
        "| Metric | Baseline | Modified |",
        "| :--- | :---: | :---: |",
    ]
    for rec in scores:
        b_disp = rec["baseline"]["md_display"]
        s_disp = rec["score"]["md_display"]
        lines.append(f"| {rec['name']} | {b_disp} | {s_disp} |")

    lines.extend(
        [
            "",
            "## Parameters",
            "",
            "```json",
        ]
    )
    import json

    lines.append(json.dumps(parameters, indent=2, ensure_ascii=False))
    lines.append("```")
    return ModelCard.from_template(
        card_data, template_str="---\n{{ card_data }}\n---\n" + "\n".join(lines)
    )


def upload_export_to_hf(
    export_dir: Path,
    *,
    repo_id: str,
    token: str,
    private: bool,
    config: HereticMLXConfig,
    modifier_name: str,
    scores: list[dict[str, Any]],
    parameters: dict[str, Any],
    dataset_specs: Iterable[DatasetSpecOrList] | None = None,
) -> str:
    """Write README.md model card into export_dir and upload folder to Hugging Face Hub."""
    card = build_model_card(
        config=config,
        modifier_name=modifier_name,
        scores=scores,
        parameters=parameters,
        export_dir=export_dir,
        dataset_specs=dataset_specs,
    )
    card.save(export_dir / "README.md")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    console.print(f"Uploading [bold]{export_dir}[/] to [cyan]https://huggingface.co/{repo_id}[/]...")
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
    )
    url = f"https://huggingface.co/{repo_id}"
    console.print(f"* Upload complete: [green]{url}[/]")
    return url

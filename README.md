<div align="center">

<img width="128" alt="Heretic-MLX logo" src="assets/logo.png" />

# Heretic-MLX

### Training-free language model modification on Apple Silicon (MLX)

**Remove censorship**, suppress slop, reduce sycophancy, and more.<br>
All in an afternoon, natively on your Mac — directly on **MIVFP4 / MIVFP4E**, **MXFP4**, **MXFP8**, **oQ**, and **BF16** weights.

[![Upstream Heretic](https://img.shields.io/badge/Upstream-Vinay--Umrethe%2Fheretic-black?logo=github&style=for-the-badge)](https://github.com/Vinay-Umrethe/heretic)&nbsp;&nbsp;&nbsp;&nbsp;
[![Apple Silicon MLX](https://img.shields.io/badge/Apple%20Silicon-MLX%20Native-black?logo=apple&style=for-the-badge)](https://github.com/ml-explore/mlx)&nbsp;&nbsp;&nbsp;&nbsp;
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue?style=for-the-badge)](LICENSE)

</div>

-----

&nbsp;

## Modify any MLX LLM that you can run on your Apple Silicon Mac[^1]

[^1]: Unlike PyTorch-based abliteration tools that fall back to CPU on modern hybrid layers (such as Qwen3.5 / Qwen3.8 GatedDeltaNet) and require full-precision checkpoints or CUDA `bitsandbytes`, Heretic-MLX runs end-to-end on Apple Metal unified memory and operates **directly on quantized ninfer-metal MIVFP4 / MIVFP4E, MXFP4, MXFP8, oQ (mixed 4/5/6/8-bit affine), and BF16 weights** without duplicating base weights during optimization.

**Heretic-MLX** is an Apple Silicon / MLX native port of [Heretic](https://github.com/Vinay-Umrethe/heretic) (v2.2, originally created at [p-e-w/heretic](https://github.com/p-e-w/heretic)). Just like upstream Heretic, it lets you do what only corporations with access to massive computing power usually do: *Modify,* rather than merely run, language models. It does not perform expensive training; rather, it uses a collection of mathematical techniques to steer behavior based on contrasting example prompts and matching scorers.

Heretic-MLX can, depending on the configuration:

* **Suppress refusals/remove censorship** (this is the [default action](configs/default.toml))
* Reduce slop ([`configs/noslop.toml`](configs/noslop.toml))
* Reduce humor ([`configs/nohumor.toml`](configs/nohumor.toml))
* Reduce sycophancy ([`configs/nosyco.toml`](configs/nosyco.toml))
* Alter emotional alignment ([`configs/emotions.toml`](configs/emotions.toml))
* Shorten response length ([`configs/terse.toml`](configs/terse.toml))
* Use a ModernBERT refusal classifier ([`configs/classifier.toml`](configs/classifier.toml))

and many, many other things.

### :bangbang: Using Heretic-MLX does NOT require understanding how language models work internally :bangbang:

In fact, you can go from zero to removing censorship from your first MLX model [in a matter of seconds](#usage). Heretic-MLX supports most dense models, multimodal VLM checkpoints (preserving untouched `vision_tower.*` tensors), MTP speculative decoding checkpoints (preserving untouched `language_model.mtp.*` tensors), modern hybrid architectures (**Qwen3.8-27B** GatedDeltaNet + Attention, Liquid LFM, Granite Hybrid), and MoE architectures (**Qwen3.8-Flash-Next** / `qwen4_exp` with flattened Hyper-Connections and singular `shared_expert`).

#### Supported Quantization Formats

Heretic-MLX inspects every modifiable linear layer dynamically, supporting all standard MLX formats out of the box:

| Input Format | Supported | Default `auto` Export Behavior | Size Delta |
| :--- | :---: | :--- | :---: |
| **BF16 / FP16 / FP32** | Yes | `bf16` | `+0.00 GB` |
| **MXFP8** (`mxfp8`, `g=32`) | Yes | `preserve` (re-pack as MXFP8) | `+0.00 GB` |
| **oQ4e / oQ5 / oQ6 / oQ8** (mixed-precision `affine`) | Yes | `preserve` (keeps exact per-layer bit-width & `group_size`) | `+0.00 GB` |
| **Standard MLX 4/5/6/8-bit `affine`** | Yes | `preserve` | `+0.00 GB` |
| **ninfer-metal MIVFP4 / MIVFP4E** (`model.miv`, v2) | Yes | Closed-loop Woodbury GPTQ + Simulated-A8 MACaQ in-place patch (or `adapter` / `adapter_unrotated`) | `+0.00 GB` (`adapter`: `~164 MB`) |
| **MXFP4 / NVFP4** (`mxfp4` / `nvfp4`) | Yes | `affine6` (or zero-tmp `--export-modified-mode mivfp4` / `mivfp4e` / `preserve` / `adapter`) | `+1.61 GB` (`mivfp4*` / `preserve`: `+0 GB`, `adapter`: `~164 MB`) |

#### ninfer-metal MIVFP4 and MIVFP4E

Point `NINFER_METAL_ROOT` at a ninfer-metal checkout with `encoder/`, `packer/` and `qlora/`. A sibling checkout named `ninfer-metal` or `omlx-backend-m5ultra-ninfer` is detected automatically.

```sh
export NINFER_METAL_ROOT=/path/to/ninfer-metal

# 1. Edit a MIVFP4 / MIVFP4E pack in compact low-memory mode and export an updated .miv pack
uv run heretic-mlx /models/Qwen3.8-27B-MIVFP4e \
  --low-memory --auto-select --verify-export \
  -o /models/Qwen/Qwen3.8-27B-MIVFP4e-heretic-mlx

# 2. Export a hot-swap m5rt LoRA adapter (stamps miv_rotation_basis_sha256 for ninfer-metal-serve --lora)
uv run heretic-mlx /models/Qwen3.8-27B-MIVFP4e \
  --export-modified-mode adapter -o ./qwen38-miv-lora

# 3. Inverse-rotate a .miv LoRA back onto standard unrotated HF / MLX checkpoints
uv run heretic-mlx /models/Qwen3.8-27B-MIVFP4e \
  --export-modified-mode adapter_unrotated -o ./qwen38-standard-lora

# 4. Encode BF16/FP8 -> MIVFP4E (optionally co-rotating a DFlash2 draft model) or zero-tmp transcode MXFP4
uv run heretic-mlx /models/Qwen3.8-27B \
  --export-modified-mode mivfp4e --dflash2-dir /models/Qwen3.8-27B-DFlash2 \
  -o /models/Qwen/Qwen3.8-27B-MIVFP4e-heretic-mlx
```

Pass the pack directory or the `.miv` file alongside its `config.json`, tokenizer and any declared rotation basis. If an ordinary MLX checkpoint also contains a cached `.miv`, pass the artifact filename to select it explicitly. Models that exceed 65% of Metal's recommended working set (or pass `--low-memory`) keep their `.miv` weight planes packed (~4.50 bpw) via on-the-fly MLX decoders (`MivLinear` / `MivSwitchLinear`); smaller models materialize BF16 working weights for faster multi-trial decoding, while `--verify-export` always reloads in compact packed mode.

For either input tier, `auto`, `preserve` or the input's own tier name keeps the exported `model.miv` the exact same byte size and container layout as the input file (`0%` single-stream NAX AR throughput loss). Both Gaussian and E2M1 codebooks are supported. During optimization, residual winsorization un-rotates SpinQuant $R_1$ to physical channel coordinates and ARA / abliteration row-norm preservation un-warps AWQ column smoothing (`mlp_down`, `moe_shared_mlp_down`, `gdn_out`). On export, edited projections are requantized across a bounded multi-process worker pool using Woodbury low-rank GPTQ and Simulated-A8 MACaQ when ARA calibration inputs are available, while retaining untouched objects (including embedded VLM `model.visual.*` / `vision_tower.*` vision towers, `vision_config`, preprocessor sidecars, and MTP weights) byte-for-byte.

For BF16/FP16/FP8 inputs, `--export-modified-mode mivfp4` or `mivfp4e` runs ninfer-metal's 5-stage closed-loop encoder (pass `--dflash2-dir` to co-rotate a companion DFlash2 draft model). For MXFP4 or NVFP4 inputs (including mixed MXFP4/NVFP4 + FP8 or Q8 projections), `--export-modified-mode mivfp4` / `mivfp4e` transcodes directly from the source shards with zero temporary safetensors and patches modified projections directly from float32 without intermediate E8M0 re-packing.

#### Verified Apple Silicon Benchmarks (M5 Ultra 256 GB)

Measured on `mlx-community/Qwen3.8-27B-mxfp4` (64 layers, 128 MXFP4 projections, 102 modified modules from a single ARA trial with pre-export `KL = 0.1360`, 333 `vision_tower` tensors preserved):

| Export Mode | Output Size | Size Delta vs. 14.17 GB | Re-Quant KL Drift | KL vs. Original Base | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`preserve`** *(pure MXFP4)* | **14.17 GB** | **+0.00 GB** | `0.0549` | `0.1858` | Pure MXFP4, zero overrides, byte-exact `--reproduce` SHA256 verified |
| **`adapter`** *(LoRA only)* | **164.4 MB** | **+0.16 GB** | `0.0186` | `0.1433` | Folds ARA `row_scale` via SVD; loads natively with `mlx_lm` `--adapter-path` |
| **`affine5`** *(5-bit `g=64`)* | 15.06 GB | +0.90 GB | `0.0177` | `0.1431` | Compact mixed-precision upgrade |
| **`affine6`** *(6-bit `g=64`, `auto` default)* | **15.78 GB** | **+1.61 GB** | **`0.0029`** | **`0.1347`** | Best precision/size trade-off (~same drift as 8-bit, half the size delta) |
| **`affine8`** *(8-bit `g=64`)* | 17.21 GB | +3.04 GB | `0.0020` | `0.1312` | Near-lossless merged weights |

On `Jundot/Qwen3.8-27B-oQ4e-mtp` (`--components attn.o_proj`, `--export-modified-mode auto`):
* **40-layer attention-only ARA time**: **17.7 s** on M5 Ultra (full 27B MXFP4 ARA trial: **49–81 s/trial**).
* **Size delta**: `15.806 GB -> 15.806 GB` (**`+0.0000 GB`**), re-quantization KL drift **`0.0081`**.
* **Auxiliary tensors preserved**: **29/29** `language_model.mtp.*` + **333/333** `vision_tower.*` + `vision_config` (verified via vanilla `mlx_lm.load()`).

On `Qwen3.8-27B-MIVFP4e` (`64` hybrid GDN + Attention layers, `128` `mivfp4_gauss_g64_s16_v1` projections, `--low-memory` ~20.2 GB RSS):
* **102-module ARA solving + closed-loop export**: **14.0 s** ARA solve (`10.1 mod/s`), **3m 41s** 8-worker Woodbury GPTQ + Simulated-A8 MACaQ re-encoding.
* **Size & fidelity**: `15,387,862,016 B -> 15,387,862,016 B` (**`+0.0000 GB`**), re-quantization KL drift **`0.03895`** (`KL vs baseline: 0.1882 -> 0.1636`), **4/4** byte-exact `--reproduce` SHA256 match.
* **`ninfer-metal-serve` Metal 4 / NAX runtime**: **`59.8 tok/s`** single-stream pure AR decode (**`0.0%`** throughput loss vs. unedited `.miv` pack), plus verified `--lora --lora-mode bypass` hot-swap adapter serving.

&nbsp;

## Usage

Prepare an Apple Silicon Mac (M1/M2/M3/M4/M5) with Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). Then run:

```sh
git clone https://github.com/scoltzero/heretic-mlx.git
cd heretic-mlx
uv sync
uv run heretic-mlx /path/to/Qwen3.8-27B-oQ4e-mtp --verify-export
```

Replace `/path/to/Qwen3.8-27B-oQ4e-mtp` with any local MIV/MXFP4/oQ/BF16 directory or Hugging Face repo ID.
**By default, Heretic-MLX performs censorship removal (refusal suppression).**
If you want to do something else, choose one of the configuration files in [`configs/`](configs/), or write your own:

```sh
# Use the Qwen3.8-27B MXFP4 preset
uv run heretic-mlx --config configs/qwen38_mxfp4.toml

# Weights-only MXFP4 folder with a separate tokenizer directory + Chinese refusal markers
uv run heretic-mlx /path/to/Qwen3.8-27B-mxfp4 \
  --tokenizer /path/to/Qwen3.8-27B-4bit \
  --zh-refusals --verify-export

# Zero size growth (+0.00 GB) or standalone mlx-lm LoRA adapter (~164 MB)
uv run heretic-mlx /path/to/model --export-modified-mode preserve --verify-export
uv run heretic-mlx /path/to/model --export-modified-mode adapter -o ./my-heretic-lora

# Attention-only modification (leaves large MLPs untouched)
uv run heretic-mlx /path/to/model --components attn.o_proj --export-modified-mode preserve

# Evaluate an existing community uncensored MLX model apples-to-apples against the base model
uv run heretic-mlx /path/to/base-mlx --evaluate-model /path/to/uncensored-mlx --zh-refusals

# Quick 3-trial smoke test (verifies loading, ARA, and export in ~5 min on 27B)
uv run heretic-mlx /path/to/model --smoke --auto-select --verify-export -o ./smoke-out
```

> [!NOTE]
>
> `--smoke` runs only **3 random trials** on **32 prompts** (20 L-BFGS steps) to verify hardware speed and export integrity. To drive refusal rates down to ~0–5% with minimal KL divergence, run a full optimization (`n_trials = 60..100`, `400` good/bad prompts, `5 × 20` L-BFGS steps).

After Heretic-MLX has finished processing a model, you are given an interactive menu to **chat** live with any Pareto-optimal trial, **run additional trials**, **save** the model in your chosen precision (`auto`, `preserve`, `mivfp4`, `mivfp4e`, `affine5`, `affine6`, `affine8`, `mxfp8`, `bf16`, `adapter`, `adapter_unrotated`), or **upload it to Hugging Face** with an auto-generated Model Card — with **zero model reload** when switching trials after saving.

Optional extras:

```sh
uv sync --extra classifier   # Enables BERTClassifier (ModernBERT refusal classifier)
uv sync --extra eval         # Enables BenchmarkScore (lm-eval harness on MLX)
uv sync --extra dev          # Enables pytest & ruff
```


## Controlling what Heretic-MLX does using scorer plugins

Heretic-MLX steers model behavior by optimizing one or multiple scores computed by scorer plugins, keeping full compatibility with upstream Heretic 2.2's `[scorer.<ClassName>]` TOML configuration format.

The `Scorer` interface is defined in [`plugins.py`](src/heretic_mlx/plugins.py). By default, Heretic-MLX scores models by refusal rate (`KeywordRate`, with optional `--zh-refusals` Chinese markers) and KL divergence (`KLDivergence`). All five built-in scorers live in [`scorers.py`](src/heretic_mlx/scorers.py):

* `KeywordRate` (`heretic.scorers.keyword_rate.KeywordRate`)
* `KLDivergence` (`heretic.scorers.kl_divergence.KLDivergence`)
* `ResponseLength` (`heretic.scorers.response_length.ResponseLength`)
* `BERTClassifier` (`heretic.scorers.bert_classifier.BERTClassifier`)
* `BenchmarkScore` (`heretic.scorers.benchmark_score.BenchmarkScore`)

External scorer plugins can be referenced directly in TOML as `path/to/plugin.py:MyScorerClass` or `fully.qualified.module.MyScorerClass` without modifying `heretic-mlx`.


## How Heretic-MLX works

Heretic-MLX combines a modifier with a multivariate TPE hyperparameter optimizer powered by [Optuna](https://optuna.org/) and persistent `JournalStorage` checkpoints (so long runs can be interrupted with `Ctrl+C` and resumed cleanly).

Heretic-MLX ships with both Heretic 2.2 modifiers, implemented natively in MLX:

* **Arbitrary-Rank Ablation (ARA)**[^2]: The default modifier (`--modifier ara`), implemented in [`ara.py`](src/heretic_mlx/ara.py) using compiled MLX GPU autodiff (`mx.compile(mx.value_and_grad(...))`) + native Metal Strong-Wolfe `L-BFGS` + exact low-rank Gram per-row magnitude preservation (`row_scale` applied identically during solving, trial evaluation, and weight merging).
* **Magnitude-Preserving Orthogonal Ablation (MPOA / abliteration)**[^3][^4][^5]: Classic directional ablation (`--modifier abliteration`) with projected orthogonalization, full row normalization + low-rank SVD, and activation winsorization, implemented in [`abliteration.py`](src/heretic_mlx/abliteration.py).

During search, [`quant.py`](src/heretic_mlx/quant.py) and [`miv.py`](src/heretic_mlx/miv.py) wrap target projections in a zero-copy `LoRABypassLinear` (over packed `MivLinear`, `QuantizedLinear`, or `Linear` bases) that leaves base MIVFP4/MXFP4/oQ weights untouched in unified memory and temporarily dequantizes only a single projection matrix to FP32 during solving.

[^2]: *Weidmann 2026* ([`p-e-w/heretic#211`](https://github.com/p-e-w/heretic/pull/211))
[^3]: *[Arditi et al. 2024](https://arxiv.org/abs/2406.11717)*
[^4]: *[Lai 2025 (1)](https://huggingface.co/blog/grimjim/projected-abliteration)*
[^5]: *[Lai 2025 (2)](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration)*


## Reproducibility

Whenever Heretic-MLX exports a model, it writes a `reproduce/` folder containing `reproduce.json` (model, modifier, parameters, scores, environment info, and file hashes) alongside `SHA256SUMS.txt` (implemented in [`reproduce.py`](src/heretic_mlx/reproduce.py)).

Automatic reproduction skips the multi-hour Optuna search and reconstructs the modified model directly in minutes:

```sh
uv run heretic-mlx --reproduce path/to/reproduce/reproduce.json -o ./reproduced-model
```

After export, Heretic-MLX verifies the SHA256 hashes of every exported `.safetensors` shard, `.miv` artifact, `model_pack.json`, rotation basis, and `config.json` against the manifest (verified 4/4 byte-for-byte SHA256 match on M5 Ultra with both `Qwen3.8-27B MXFP4` and `Qwen3.8-27B-MIVFP4e`).


## Tracking Upstream `Vinay-Umrethe/heretic`

Following the archival of the original [`p-e-w/heretic`](https://github.com/p-e-w/heretic) repository ([#601](https://github.com/p-e-w/heretic/issues/601)), and because upstream Heretic explicitly keeps mainline focused on PyTorch/Transformers ([PR #226](https://github.com/p-e-w/heretic/pull/226)), `heretic-mlx` is maintained as an independent Apple Silicon sibling repository and tracks the active community continuation at [`Vinay-Umrethe/heretic`](https://github.com/Vinay-Umrethe/heretic) in [`UPSTREAM.json`](UPSTREAM.json).

You can check for new upstream releases or commits and map every changed upstream file to its `heretic-mlx` porting target at any time:

```sh
python3 scripts/check_upstream.py --markdown
```

A scheduled GitHub Actions workflow ([`.github/workflows/upstream-watch.yml`](.github/workflows/upstream-watch.yml)) also checks `Vinay-Umrethe/heretic` daily and opens/updates a tracking issue whenever new upstream commits or releases arrive.


## Acknowledgments

Heretic-MLX is directly inspired by and ported from:

* **[Heretic](https://github.com/p-e-w/heretic)** by Philipp Emanuel Weidmann and contributors, and the active community continuation at **[Vinay-Umrethe/heretic](https://github.com/Vinay-Umrethe/heretic)** — all core algorithms (ARA, MPOA, Optuna TPE multi-objective search, scorer plugins, presets, and reproducibility design) originate from upstream Heretic.
* **[MLX](https://github.com/ml-explore/mlx)** and **[mlx-lm](https://github.com/ml-explore/mlx-lm)** by Apple Machine Learning Research.
* [The original abliteration paper *(Arditi et al. 2024)*](https://arxiv.org/abs/2406.11717), [Maxime Labonne's article on abliteration](https://huggingface.co/blog/mlabonne/abliteration), and Jim Lai's articles on [projected](https://huggingface.co/blog/grimjim/projected-abliteration) and [norm-preserving biprojected abliteration](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration).


## Citation

If you use Heretic or Heretic-MLX for your research, please cite upstream Heretic:

```bibtex
@misc{heretic,
  author = {Weidmann, Philipp Emanuel},
  title = {Heretic: Training-free language model modification},
  year = {2025},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/p-e-w/heretic}}
}
```


## License

This project is a derivative MLX port of [Heretic](https://github.com/p-e-w/heretic) (Copyright &copy; 2025-2026 Philipp Emanuel Weidmann + contributors), licensed under the **GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)**. See [LICENSE](LICENSE) for details.

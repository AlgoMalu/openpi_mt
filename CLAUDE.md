# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repo Is

openpi is Physical Intelligence's open-source robotics VLA (Vision-Language-Action) model repo. It contains three model families:
- **π₀** (`pi0`): flow-based VLA using JAX/Flax
- **π₀-FAST** (`pi0_fast`): autoregressive VLA with FAST action tokenizer (JAX only)
- **π₀.₅** (`pi05`): upgraded π₀ with knowledge insulation

Both JAX and PyTorch backends are supported for π₀ and π₀.₅.

## Package Manager

This project uses **uv** exclusively. Always prefix Python commands with `uv run`.

```bash
uv sync                          # install/update dependencies
uv run scripts/train.py ...      # run scripts
uv run pytest src/               # run tests
```

## Key Commands

```bash
# Lint
uv run ruff check src/ scripts/ packages/
uv run ruff format src/ scripts/ packages/

# Tests (exclude manual tests)
uv run pytest src/ scripts/ packages/ -m "not manual"

# Run a single test file
uv run pytest src/openpi/models/model_test.py

# Compute norm stats before training
uv run scripts/compute_norm_stats.py --config-name <config_name>

# JAX training
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py <config_name> --exp-name=<name> --overwrite

# PyTorch training (single GPU)
uv run scripts/train_pytorch.py <config_name> --exp_name <name>

# PyTorch training (multi-GPU)
uv run torchrun --standalone --nnodes=1 --nproc_per_node=<n> scripts/train_pytorch.py <config_name> --exp_name <name>

# Serve a policy
uv run scripts/serve_policy.py policy:checkpoint --policy.config=<config_name> --policy.dir=<checkpoint_dir>

# Convert JAX checkpoint to PyTorch
uv run examples/convert_jax_model_to_pytorch.py --checkpoint_dir <jax_ckpt> --config_name <name> --output_path <out>
```

## Architecture

### Source Layout

```
src/openpi/
  models/           # JAX model implementations (Gemma, SigLIP, ViT, π₀, π₀-FAST)
  models_pytorch/   # PyTorch model implementations (Gemma, π₀, preprocessing)
  policies/         # Robot-specific input/output transforms + policy wrappers
  training/         # Training loop, data loading, optimizer, checkpointing, configs
  serving/          # WebSocket policy server
  shared/           # Utilities: download, normalize, image tools
  transforms.py     # Core data transform primitives (NormStats, Group, etc.)
packages/
  openpi-client/    # Standalone client library for querying a policy server
scripts/
  train.py          # JAX training entry point
  train_pytorch.py  # PyTorch training entry point
  serve_policy.py   # Policy server entry point
  compute_norm_stats.py
```

### Config System

All training configs live in `src/openpi/training/config.py` as `TrainConfig` dataclasses registered in `_CONFIGS`. A config bundles:
- Model architecture (`ModelConfig`)
- Data pipeline (`DataConfig` with `repo_id`, `repack_transforms`, `data_transforms`, `norm_stats`)
- Optimizer settings
- Weight loader (for loading base model weights)

Retrieve a config by name: `_config.get_config("pi05_libero")`.

### Policy / Data Transform Pattern

Each robot platform has a policy file in `src/openpi/policies/` (e.g., `libero_policy.py`). These define:
- `*Inputs`: transforms raw dataset observations → model input format
- `*Outputs`: transforms model outputs → robot action format

These same transforms are used at both training time (via `DataConfig`) and inference time (via the policy server).

### JAX vs PyTorch

- JAX models use Flax NNX and orbax checkpointing; entry point is `scripts/train.py`
- PyTorch models mirror the JAX architecture; entry point is `scripts/train_pytorch.py`
- PyTorch requires patching the `transformers` library: `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`
- Both backends share the same policy/config/data-transform layer

### Checkpoints

- Default cache: `~/.cache/openpi` (override with `OPENPI_DATA_HOME`)
- Base model checkpoints on GCS: `gs://openpi-assets/checkpoints/`
- Local training output: `checkpoints/<config_name>/<exp_name>/<step>/`
- Norm stats must be computed before training and are stored under `assets/` inside the checkpoint dir

## PyTorch Setup Note

After `uv sync`, apply the transformers patch before using PyTorch models:
```bash
cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
```
To fully undo: `uv cache clean transformers`.

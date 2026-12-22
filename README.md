# Forged In Tokens (FIT)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C.svg)](pyproject.toml)
[![Studio UI](https://img.shields.io/badge/Studio-React%20%2B%20FastAPI-06B6D4.svg)](ui/package.json)

**Forged In Tokens (FIT)** is a local-first Thai, English, and bilingual LLM pretraining, post-training, evaluation, surgery, export, and headless compute Studio. It pairs a deterministic Python CLI and headless remote compute server with a React + FastAPI scientific workstation (`fit studio`).

---

## What FIT Does

FIT covers the full lifecycle of training and adapting small-to-medium language models on consumer GPUs (including Blackwell RTX 50-series), remote Linux GPU nodes, or CPU — organized into **14 Studio workspaces across 5 groups**:

| Group | Workspaces |
| --- | --- |
| **PREPARE** | **Overview**, **Dataset Search**, **Data & Parquet Lab**, **Tokenizer & Packer** |
| **PRETRAIN** | **Model & Config**, **Pre-Flight Prober**, **Mission Control** |
| **POST-TRAIN** | **SFT Training**, **Model Tuning** |
| **EVALUATE & EXPORT** | **Eval & Benchmarks**, **Checkpoints & Surgery**, **Export & Playground** |
| **SYSTEM & DOCS** | **Cloud Fleet & Keys**, **Program Guide** |

Key capabilities:

- **Thai-Aware Cleaning & Leak-Free Holdout:** 16 modular cleaner plugins (`thai_nfc`, `thai_tone_normalize`, `strip_zero_width`, `tis620_mojibake`, `thai_heuristics`, `english_gopher_fineweb`, `lid_router`, disk-backed `minhash_lsh`, safe AST custom filters, and more) with canonical Unicode fingerprinting (`holdout_filter.bin`) and cryptographic validation binding (`validation_binding.json`).
- **Script-Isolated Tokenizers & BOS-Aligned Packing:** `byte_level_bpe` and `unigram_lm` tokenizers with `bilingual_script_isolated` pre-tokenization (zero Thai–Latin glue tokens), byte-weighted language sampling, mod-16 vocab alignment, Cross-Lingual Tokenization Tax auditing, and `bos_best_fit` / `concat_eos` sequence packing with block-diagonal causal masking. Also supports zero-copy **Direct Parquet Streaming** mode.
- **Modular Pretraining & Forensics:** Explicit-dtype Transformer (`DecoderOnlyLM`) with `rmsnorm` / `layernorm` / `dynamic_tanh`, `rope` / `yarn_rope`, `swiglu` / `geglu` / `relu2`, `qk_norm`, optional **Looped Transformer** gated passes and **Multi-Token Prediction (MTP)** heads, `NorMuon` / `Muon` / `AdamW` / `AdamW-8bit` / `Lion`, `WSD` cooldown branching, optional `liger-kernel` / `torchao` / `bitsandbytes` kernels, Tier 0–3 telemetry, and crash-resumable detached workers with Flight Recorder eager replay.
- **Conversational Post-Training & Adapter Tuning:** Assistant-only **SFT**, **LoRA / NF4 QLoRA**, **DPO** (with frozen reference or precomputed reference log-probs), non-destructive checkpoint branching, exact token-level loss mask previews, strict train/validation separation, OpenAI-format tool calling (`tools`), Teacher draft generation, optional learned script-control gate, and dense HF backbone import (Llama, Mistral, Qwen2, Qwen3, Qwen3.5 text decoder).
- **Model Surgery & Export:** Depth Up-Scaling (`DUS`), vocabulary resize, Continued Pretraining (`CPT`) loading, HuggingFace `safetensors` export, native-to-PEFT adapter export, multi-adapter linear/TIES merging, automated `llama.cpp` GGUF conversion with Ollama `Modelfile` generation, Markdown Model Cards, and interactive Top-K / MCP tool playground.
- **Headless Remote Server & Hybrid Cloud Runs:** Authenticated `fit-server` with bearer-token security, loopback SSH tunneling with optional automatic remote install, per-tab remote server switching, multi-node job dispatch (independent jobs; no DDP/FSDP), and hybrid cloud TPU/GPU shard transfer (GCS, private Hugging Face Hub, Supabase).

---

## Quick Install (Linux & Windows)

FIT uses Python 3.12 (managed automatically via [`uv`](https://docs.astral.sh/uv/)) and Node.js 20+ (optional — only needed to build the Studio web UI; skipped automatically in `--headless` mode).

### Linux / macOS

**One-line install (clones the repo to `~/Forged-In-Tokens`):**

```bash
curl -fsSL https://raw.githubusercontent.com/nonsensitydev/Forged-In-Tokens/main/install.sh | bash
```

**Or from a cloned repository:**

```bash
git clone https://github.com/nonsensitydev/Forged-In-Tokens.git
cd Forged-In-Tokens
./install.sh
```

Common flags (pass with `bash -s -- <flags>` for the one-liner):

| Flag | Purpose |
| --- | --- |
| `--cpu` | Install CPU-only PyTorch |
| `--cuda <cu126\|cu128\|cu130>` | Override PyTorch CUDA wheel channel (default: auto-detected from `nvidia-smi`) |
| `--headless` | Skip Node.js / Studio UI build (ideal for remote `fit-server` GPU nodes) |
| `--desktop` | Install optional `pywebview` native desktop window extra |
| `--blackwell` | Install optional `liger-kernel`, `torchao`, and `bitsandbytes` extras |
| `--dir <path>` | Target clone directory when run outside a FIT repo (or set `FIT_INSTALL_DIR`) |
| `--no-link` | Skip creating `~/.local/bin/fit` and `~/.local/bin/fit-server` symlinks |
| `-h`, `--help` | Show installer usage |

### Windows (10 / 11)

**Double-click installer (from a cloned or extracted repo):**
Run **`install.bat`**. It invokes `install.ps1`, installs `uv` if missing, detects your NVIDIA CUDA version via `nvidia-smi`, sets up Python 3.12 and PyTorch, builds the Studio UI (if Node.js 20+ is installed), and runs a CLI smoke check.

**PowerShell one-liner (clones the repo to `%USERPROFILE%\Forged-In-Tokens`):**

```powershell
irm https://raw.githubusercontent.com/nonsensitydev/Forged-In-Tokens/main/install.ps1 | iex
```

**PowerShell from a cloned repository with options:**

```powershell
.\install.ps1 -Cuda cu128 -Blackwell
```

| Flag | Purpose |
| --- | --- |
| `-Cpu` | Install CPU-only PyTorch |
| `-Cuda <cu126\|cu128\|cu130>` | Override PyTorch CUDA wheel channel (default: auto-detected from `nvidia-smi`) |
| `-Headless` | Skip Node.js / Studio UI build |
| `-Desktop` | Install optional `pywebview` native desktop window extra |
| `-Blackwell` | Install optional `liger-kernel`, `torchao`, and `bitsandbytes` extras |
| `-InstallDir <path>` | Target clone directory when run outside a FIT repo (or set `FIT_INSTALL_DIR`) |
| `-Help` | Show installer usage |

> **CUDA auto-detection:** Driver CUDA `>= 13.0` uses the locked `cu130` environment (`uv sync --locked`). Drivers reporting `12.8–12.9` select `cu128`, `12.6–12.7` select `cu126`, and systems without an NVIDIA GPU (or `< 12.6`) default to `cpu`. On macOS, PyTorch is installed from PyPI via `uv sync --locked`.

### Manual Installation

```bash
git clone https://github.com/nonsensitydev/Forged-In-Tokens.git
cd Forged-In-Tokens

# Python environment & FIT CLI
uv sync --locked --python 3.12 --no-dev
# Optional extras: --extra desktop   --extra blackwell

# Build offline Studio UI assets into ui/dist/ (requires Node.js 20+)
cd ui
npm ci
npm run build
cd ..

# Verify
uv run fit --help
uv run fit hardware --device cpu
```

---

## Quick Start

### Launch FIT Studio GUI

- **Windows:** Double-click **`Open FIT Studio.cmd`** (or drag a project folder onto it to open that project directly).
- **Linux / macOS:** Run **`./open-fit-studio.sh`** (or `./open-fit-studio.sh path/to/project`).
- **Any OS (terminal):**
  ```bash
  fit studio                              # uses ~/.local/bin symlink on Linux
  uv run fit studio --projects-root ./projects --port 8420
  ```

Useful `fit studio` flags: `--project <dir>`, `--projects-root <dir>`, `--port <n>`, `--host 127.0.0.1`, `--no-open`, `--desktop`.

### Pretraining Workflow

1. **Create a project:** Click **+ Create New Project…** in the top switcher (choose any preset such as `5m_starter` for quick local testing or `340m_deep_thin` / `500m_dense` / `800m_dense` with `en`, `th`, or `th_en`).
2. **Add data (Data & Parquet Lab):** Link a local/external folder of `.parquet` files in **Direct (No Copy)** mode, customize cleaners if needed, and run **Full Pipeline** (or **Direct Parquet Streaming** to avoid unpacking shards).
3. **Configure & probe:** Review tokenization tax and packing in **Tokenizer & Packer**, tune architecture/optimizer/Looped/MTP in **Model & Config**, and run **Pre-Flight Prober** for parity checks, VRAM sweep, and ETA.
4. **Train, evaluate & export:** Launch detached training in **Mission Control**, monitor live Tier 0–3 telemetry, run validation/JSONL benchmarks in **Eval & Benchmarks**, scale/resize in **Checkpoints & Surgery**, and export to HuggingFace / GGUF / `MODEL_CARD.md` in **Export & Playground**.

### Headless CLI Pretraining Example

```bash
uv run fit init --model 340m_deep_thin --lang th_en --project projects/my_llm
uv run fit inspect -p projects/my_llm --parquet "corpus/*.parquet"
uv run fit prepare -p projects/my_llm --parquet "corpus/*.parquet" --workers 2
uv run fit verify -p projects/my_llm
uv run fit probe -p projects/my_llm
uv run fit train -p projects/my_llm --max-steps 500
```

### SFT, QLoRA & DPO Quick Start

```bash
# Convert JSONL/Parquet into deduplicated train/validation conversation splits
uv run fit conversations dataset.jsonl -p projects/my_llm

# Assistant-only SFT or DPO branching from an existing checkpoint
uv run fit finetune train.jsonl -p projects/my_llm --validation validation.jsonl --parent CHECKPOINT_DIR --stage sft --max-steps 20 --detach

# Test a single chat prompt against a branched checkpoint
uv run fit chat "สวัสดีครับ" -p projects/my_llm --checkpoint CHECKPOINT_DIR
```

See [docs/conversations.md](docs/conversations.md) and [docs/model-tuning.md](docs/model-tuning.md) for QLoRA presets, ChatML/Qwen3.5 templates, script gates, and tool calling.

---

## Built-in Model & Language Presets

All presets live under `fit/config/presets/` and use SwiGLU, pre-RMSNorm, QK-Norm, RoPE (`rope_theta: 500000`), tied embeddings, `z_loss_weight: 1e-4`, and `depth_scaled` initialization.

| Model preset | `d_model` | Layers | Heads / KV | `head_dim` | `mlp_hidden_dim` | Nominal tokens | Warmup | Target batch |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `5m_starter` | 128 | 4 | 2 / 2 | 64 | 384 | 10M | 200K | 16,384 |
| `50m_micro` | 512 | 10 | 8 / 4 | 64 | 1,408 | 1B | 20M | 65,536 |
| `125m_nano` | 768 | 14 | 12 / 4 | 64 | 2,048 | 2.5B | 50M | 131,072 |
| `340m_deep_thin` | 960 | 30 | 15 / 5 | 64 | 2,688 | 7B | 100M | 262,144 |
| `500m_dense` | 1,280 | 26 | 20 / 5 | 64 | 3,584 | 10B | 150M | 262,144 |
| `800m_dense` | 1,536 | 30 | 24 / 6 | 64 | 4,096 | 16B | 200M | 524,288 |
| `1b_dense` | 2,048 | 20 | 32 / 8 | 64 | 5,632 | 20B | 250M | 524,288 |
| `1_5b_dense` | 2,048 | 28 | 16 / 4 | 128 | 6,144 | 30B | 300M | 524,288 |
| `3b_dense` | 3,072 | 28 | 24 / 8 | 128 | 8,192 | 60B | 500M | 1,048,576 |
| `7b_dense` | 4,096 | 32 | 32 / 8 | 128 | 14,336 | 140B | 1B | 1,048,576 |

| Language preset | Profile |
| --- | --- |
| `en` | English corpus cleaning, GPT-4-style pre-tokenizer, English eval prompts |
| `th` | Thai Unicode repair, Thai heuristics, `thai_native` pre-tokenizer, Thai eval prompts |
| `th_en` | Bilingual Thai + English (55/45 byte-weighted tokenizer sampling, `bilingual_script_isolated` pre-tokenizer, `code_switch` holdout split) |

A separate 470M-parameter Thai hybrid recipe is provided at [configs/thai470.yaml](configs/thai470.yaml).

---

## CLI & Utility Tools Reference

### Core `fit` Commands

| Command | Description |
| --- | --- |
| `fit studio` | Launch the local Studio GUI and Control Plane (loopback-only) |
| `fit init` | Create a new project with resolved `fit.yaml` and WAL-backed `fit.db` |
| `fit compose` | Resolve and print merged preset + YAML + `--set` config without writing files |
| `fit plugins` | List all registered plugins and Pydantic parameter schemas |
| `fit hardware` | Probe CUDA/NVML device properties and installed optional packages |
| `fit inspect` | Inspect Parquet source schemas, row counts, and file sizes |
| `fit prepare` | Clean, partition holdout, train tokenizer, and pack shards (`--until clean\|tokenizer\|tokenizer_streaming\|pack`) |
| `fit audit` | Measure Thai/English token ratio on paired JSONL sentences |
| `fit verify` | Rehash registered artifacts, manifests, parents, and source inputs |
| `fit probe` | Run pre-flight operator parity, VRAM sweep, and throughput ETA |
| `fit train` | Run or resume local pretraining |
| `fit conversations` | Convert JSONL/Parquet into deduplicated SFT or DPO splits |
| `fit finetune` | Branch a checkpoint for assistant-only SFT or preference DPO |
| `fit chat` | Generate a reply from a conversational checkpoint and its saved template |
| `fit surgery` | Run `dus` (depth upscale), `vocab-resize`, or `cpt` loading |
| `fit export` | Export a checkpoint to `hf`, `gguf`, or `model-card` |
| `fit worker` | Execute a detached worker job specification JSON (used by Studio supervisor) |

### Headless Server (`fit-server`)

Run on a remote Linux/Windows GPU machine (binds `127.0.0.1:8420` with bearer-token auth by default):

```bash
fit-server --name "GPU Box" --projects-root /data/fit_projects --port 8420
# On your local workstation:
ssh -N -L 8421:127.0.0.1:8420 user@gpu-server
```

Connect from Studio via **Local → Add server** (or use **SSH tunnel** auto-setup). See [docs/server.md](docs/server.md) for TLS, reverse-proxy, and filesystem hardening options.

### Helper Scripts (`tools/`)

| Script | Usage |
| --- | --- |
| `tools.export_peft` | Export a native FIT LoRA/QLoRA adapter to HuggingFace PEFT format |
| `tools.merge_hf_lora` | Merge a PEFT LoRA adapter directly into local HF safetensors shards |
| `tools.merge_soup` | Merge multiple PEFT adapters using linear scaling or TIES-Merging |
| `tools.backup_adapter` | Commit and checksum-verify a PEFT adapter to a private HF dataset |
| `tools.queue_adapter` | Import a local HF model and run a portable LoRA/QLoRA recipe via the job queue |
| `tools.fetch_thai_chat` | Download pinned public Thai conversation datasets with SHA-256 checks |
| `tools.prepare_thai_chat` | Filter and split the downloaded Thai chat sources into a 1K-context starter set |
| `tools.thai_chat` | Interactive local CLI chat for merged Qwen3.5 text models (with tool proposals) |
| `tools.thai_eval` | Constrained Thai multiple-choice evaluation (ThaiExam / Belebele) |
| `tools.thai_ifeval` | Deterministic Thai IFEval runner (`--data path/to/ifeval_th.jsonl`) |
| `tools.thai_select` | Select the best adapter checkpoint on dev split and evaluate a locked choice |
| `tools.thai_tools_eval` | Greedy Thai native function-calling evaluation (never executes tools) |

---

## Plugin Architecture

FIT exposes **12 validated registries** extendable via the `fit.plugins` Python entry point group:

| Registry | Built-in plugins |
| --- | --- |
| `cleaner` | `char_ngram_rep`, `custom_expr_filter`, `custom_regex_filter`, `english_gopher_fineweb`, `length_bounds`, `lid_router`, `minhash_lsh`, `ngram_repetition`, `script_ratio`, `strip_zero_width`, `thai_heuristics`, `thai_nfc`, `thai_tone_normalize`, `tis620_mojibake`, `unicode_nfc`, `word_ngram_rep` |
| `tokenizer` | `byte_level_bpe`, `unigram_lm` |
| `pretokenizer` | `bilingual_script_isolated`, `gpt4_en`, `thai_native` |
| `packer` | `bos_best_fit`, `concat_eos` |
| `norm` | `dynamic_tanh`, `layernorm`, `rmsnorm` |
| `pos_emb` | `rope`, `yarn_rope` |
| `attention` | `gqa` |
| `mlp` | `geglu`, `relu2`, `swiglu` |
| `optimizer` | `adamw`, `adamw_8bit`, `lion`, `muon`, `normuon` |
| `schedule` | `constant`, `cosine`, `linear`, `wsd` |
| `kernel` | `chunked_torch`, `eager`, `liger_cute`, `liger_cutile`, `torchao_float8`, `torchao_mxfp8` |
| `surgery` | `cpt_load`, `depth_upscale`, `vocab_resize` |

Run `fit plugins` to dump full machine-readable Pydantic parameter schemas.

---

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `FIT_PROJECTS_ROOT` | Default parent directory for FIT projects, hybrid runs, and Thai corpora |
| `FIT_THAI_CORPUS` | Root directory for Thai corpora (default: `<projects_root>/datasets/thai_corpus`) |
| `FIT_HYBRID_ROOT` | Experiment directory for hybrid 470M training (default: `<projects_root>/thai470`) |
| `FIT_SERVER_TOKEN` | Bearer token for `fit-server` (prefer this or `--token-file` over CLI arguments) |
| `LLAMA_CPP_DIR` | Directory containing `llama.cpp` converter/quantize binaries for GGUF export |
| `CUDA_VISIBLE_DEVICES` | Restrict visible physical GPUs before launching FIT or `fit-server` |
| `FIT_INSTALL_DIR` | Override default clone directory used by `install.sh` / `install.ps1` |

---

## Documentation

- **[Complete Program Guide (`GUIDE.md`)](GUIDE.md)** — Studio quick start, zero-copy multi-part Parquet importing, project storage layout, and deep dive into FIT's architecture
- **[Conversational Training (`docs/conversations.md`)](docs/conversations.md)** — Thai starter dataset, templates, SFT/DPO workflow, Teacher mode, and headless setup
- **[Model Tuning & QLoRA (`docs/model-tuning.md`)](docs/model-tuning.md)** — Choosing tuning methods, Thai QLoRA preset, script gates, Looped Transformer & MTP, supported backbones
- **[Post-Training Engine & API (`docs/posttrain.md`)](docs/posttrain.md)** — Input JSONL schemas, exact masking invariants, checkpoint branching, and `/api/posttrain` reference
- **[Headless Server & Clustering (`docs/server.md`)](docs/server.md)** — Authentication, SSH tunnels, TLS, per-tab remote proxying, security defenses, and multi-node job cluster API
- **[Hybrid Thai 470M Training (`docs/hybrid.md`)](docs/hybrid.md)** — Local pack & smoke checks, PyTorch/XLA and JAX/Flax cloud training, GCS / HF Hub / Supabase sync, and cooldown
- **[Client Workflows (`docs/client-workflows.md`)](docs/client-workflows.md)** — Dataset search, ETA estimation, SSH setup, cloud budget tracking, and function-calling training
- **[Validation Integrity (`docs/validation.md`)](docs/validation.md)** — Canonical Unicode fingerprinting, `holdout_filter.bin`, `validation_binding.json`, and fail-closed policies

---

## Development & Testing

```bash
uv sync --locked --python 3.12            # includes dev group (pytest, ruff)
uv run ruff check fit tests tools
uv run python -m pytest -q

cd ui
npm ci
npm run build
```

Optional local-asset parity tests are automatically skipped unless you opt in by setting `FIT_LOCAL_THAI_PROJECT` or `FIT_LOCAL_QWEN35_DIR`.

---

## License

Licensed under the [GNU General Public License v3.0](LICENSE) (`GPL-3.0-or-later`).

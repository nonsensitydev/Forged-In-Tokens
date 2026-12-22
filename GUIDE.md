# Forged In Tokens (FIT) — Complete Program Guide

Welcome to **Forged In Tokens (FIT)** — a local-first, modular pretraining workbench and scientific visualization studio built specifically for **Thai, English, and bilingual Thai+English LLMs** on single-GPU consumer/workstation hardware (such as RTX 5060 Ti 16 GB Blackwell) or CPU.

Everything in FIT is real, inspectable, and customizable directly in the GUI or via `fit.yaml` / CLI. There is **no built-in test corpus**: you bring your own `.parquet` datasets at runtime.

---

## 1. Quick-Start Workflow (Studio GUI)

Launch the local Studio server from inside `forged-in-tokens/`:

```sh
uv run fit studio
```

Then follow these steps in the web UI (`http://127.0.0.1:8420`):

1. **Create (or Open) a Project (Optional External Drive):**
   - Use the **Project Switcher** dropdown in the top header and choose **`+ Create New Project…`**, or use **1. Overview & Lineage**.
   - Optionally choose a **Project Parent Folder** via **Browse…** (for example `E:\FIT_Projects`) so artifacts, shards, temporary cleaning indexes, checkpoints, and exports live directly on your external drive rather than your PC's C: drive. Use **Open Folder…** in **1. Overview & Lineage** to reopen any existing external project later.
2. **Link Data, Customize Cleaners & Build Shards (Workspace 2 — Data & Parquet Lab):**
   - **Step 1 (Add Dataset):** **Direct from Folder / External Drive (No Copy)** is the default — paste a folder/file/glob path or click **Browse Drives / Folders…** to pick any folder on an external drive (e.g., `E:\datasets\thai_corpus`), click **Link Folder Directly (No Copy)** (**0 bytes are copied**). Switch to **Copy into Project Folder** only if you intentionally want files copied into `<project>/data/imported/`.
   - **Step 2 (Optional Cleaning & Inspection):** Optionally run **Preview Cleaning on 25 Sample Rows**, **Inspect Full Corpus Stats** (live progress & ETA), or customize/reorder/enable/disable any of the 16 cleaner plugins and curriculum weights right in the page.
   - **Step 3 (Build Training Shards):** Choose **Clean Only**, **Clean + Train Tokenizer**, or **Full Pipeline: Clean + Tokenizer + Pack Shards**, then click **Start Data Preparation**. Watch the live 4-stage pipeline stepper, current activity, throughput, and ETA right in the page or in the global top bar.
3. **Customize Tokenizer & Sequence Packing (Workspace 3 — Tokenizer & Packer):**
   - Choose `byte_level_bpe` or `unigram_lm`, `bilingual_script_isolated` / `thai_native` / `gpt4_en`, vocabulary size (mod-16 aligned), language byte weights, special tokens, and `bos_best_fit` vs `concat_eos`.
   - Test tokenization live in the interactive Colorizer and inspect Zipf curves, Cross-Lingual Tokenization Tax, and BOS-aligned sequence strips.
4. **Tune Architecture, Optimizers & Schedule (Workspace 4 — Model & Config):**
   - Switch between the **5-Tab Visual Parameter Editor** (`Experiment`, `Model Arch`, `Precision & Kernels`, `Optimizer & Schedule`, `Telemetry & Watchdog`) and the live-synced offline **Monaco YAML Editor**.
   - Watch Parameter Treemap and VRAM Budget charts update immediately, then click **Save fit.yaml \***.
5. **Run Pre-Flight Hardware Probe (Workspace 5 — Pre-Flight Prober):**
   - Click **Run Pre-Flight Probe** to run numerical kernel parity checks, sweep micro-batch sizes & gradient checkpointing modes, measure peak VRAM & MFU, and apply optimal settings.
6. **Train & Monitor Live (Workspace 6 — Mission Control):**
   - Enter a run name and click **Start Training**.
   - Monitor live Tier 0 (loss, Tok/s, MFU, step breakdown), Tier 1 (per-component grad norms, NorMuon ortho residual, UWR matrix), Tier 2 (attention max-logit, entropy, MLP sparsity, cosine similarity), and Tier 3 (Flight Recorder incidents & eager replay). Pause/Resume atomically or Branch WSD Cooldown at any time.
7. **Evaluate, Surgically Scale & Export (Workspaces 7–9):**
   - Track multi-split validation BPB (`th`, `en`, `code_switch`), import custom `.jsonl` multiple-choice benchmarks, run Depth Up-Scaling (`DUS`) / Vocab Resize / `CPT`, export HuggingFace `safetensors` / GGUF / `MODEL_CARD.md`, and inspect Top-K token probabilities in the Inference Playground.

---

## 2. How to Import Single & Multi-Part `.parquet` Datasets (Zero-Copy vs Copy)

Datasets commonly arrive split across multiple shard files (for example: `train-00000-of-00016.parquet`, `part-001.parquet`, or nested `web/*.parquet`). In **2. Data & Parquet Lab**, FIT defaults to **Direct (Zero-Copy)** mode so external drive datasets are never copied unless you explicitly choose Copy mode:

### Method A: Direct from Folder / External Drive (Default — 0 Bytes Copied)
- Paste a path (for example `E:\datasets\thai_shards`, `E:\datasets\part-*.parquet`, or `E:\datasets\**\*.parquet`) **or** click **Browse Drives / Folders…** to pick any mounted local or external drive and navigate into your folder.
- Click **Probe Schema** to read Parquet headers & row counts directly from disk (without scanning text bodies) and verify/pick `text_column` (`text`, `content`, `document`, `body`, `sentence`, or auto-detected string column).
- Click **Link Folder Directly (No Copy)**. FIT writes only the path pointer into `fit.yaml` (`0` bytes copied).

### Method B: Copy into Project Folder (Opt-In)
- Switch Storage Mode to **Copy into Project Folder (data/imported/)** when you intentionally want a self-contained copy inside `<project>/data/imported/<source_name>/`.
- You can either paste/browse a local path and click **Copy into Project & Add Source** (which verifies free disk space first), or drag-and-drop / click **Select .parquet Files** / **Select Folder**.
- **Safe Staging Guardrail:** Browser drag-and-drop and file pickers **never auto-copy**. FIT stages the selection first, shows the exact file count, total GiB, and project drive free space, and lets you switch to **Browse Drives / Folders Instead (No Copy)** or click **Confirm & Copy**.
- **CLI equivalent:** `uv run fit prepare -p projects/my_llm --parquet "E:\datasets\*.parquet" --workers 4`.

> **Low-Space / External-Drive Options (Stream Directly OR Relocate Buckets):**
> 1. **Direct Parquet Streaming Mode (Minimal PC Space):** In **2. Data & Parquet Lab**, link your external folder in Direct mode and run **Direct Parquet Streaming (Tokenizer Only)** (`until="tokenizer_streaming"`). FIT stores only `tokenizer.json` + tiny validation splits (**~5–30 MB total**) on your PC and streams raw `.parquet` batches straight from your external drive in **6. Mission Control** (**0 B dataset copied or unpacked**).
> 2. **Per-Action Storage Relocation & Resource Estimates:** Every action panel (Prepare, Train, Probe, Eval, Surgery, Export) displays live **estimated Disk, Target Drive, Drive Free Space, VRAM, and RAM** alongside a **Change Drive / Folder…** button (`project.storage.{artifacts_dir, scratch_dir, checkpoints_dir, exports_dir}` in `fit.yaml` and **1. Overview → Storage & Drive Map**). Keep metadata/weights on your PC and point heavy `artifacts/`, `.scratch/`, `checkpoints/`, or `exports/` onto any drive.

---

## 3. Where All Important Files Are Stored

Every FIT project lives in its own self-contained directory (default root: `<repo>/projects/<project_slug>/`):

| Path inside `<project>/` | Purpose |
|---|---|
| `fit.yaml` | Validated canonical configuration for data, tokenizer, model, precision, optimizers, schedule, and watchdogs. |
| `fit.db` | SQLite WAL database storing project identity, immutable artifact SHA-256 digests, run metadata, Tier 0–3 metrics, Flight Recorder incidents, eval samples, and benchmark scores. |
| `data/imported/<source>/` | Uploaded single/multi-part `.parquet` files saved via GUI drag-and-drop / file picker. |
| `artifacts/raw/<sha256>/` | `sources.json` recording exact input Parquet file hashes and row/byte counts. |
| `artifacts/clean/<sha256>/` | Leakage-free `train.jsonl` and `val.jsonl` plus per-step cleaning funnel & LID statistics. |
| `artifacts/tokenizer/<sha256>/` | Trained `tokenizer.json` and held-out Cross-Lingual Tokenization Tax report `tax.json`. |
| `artifacts/pack/<sha256>/` | Binary uint16/uint32 training shards (`shard_0000.bin`), JSONL span indexes (`shard_0000.idx`), and per-split validation shards (`val_th.bin`, `val_en.bin`, `val_code_switch.bin`). |
| `probes/` | `probe_<timestamp>.json` outputs from the Pre-Flight Hardware Prober (parity diffs, VRAM/MFU sweep). |
| `jobs/<job_id>/` | Detached OS worker IPC directory: `job.json`, `control.json`, `events.jsonl`, `worker.log.jsonl`, `status.json`. |
| `runs/<run_id>/` | `metrics.jsonl` streaming backup and optional 5-step Chrome PyTorch Profiler traces (`trace_*.json`). |
| `checkpoints/<run_id>/step_XXXXXXXX/` | Atomic checkpoints (`model.pt`, `optimizer.pt`, `trainer_state.json`, `config.resolved.yaml`, `tokenizer.json`, `telemetry_snapshot.json`). |
| `surgery/` | Output checkpoints created by Depth Up-Scaling (`dus`), Vocabulary Resize (`vocab_resize`), or CPT loading (`cpt`) with `surgery_provenance.json`. |
| `exports/` | HuggingFace `safetensors` directories (`model.safetensors`, `config.json`, `tokenizer.json`), GGUF files, and `MODEL_CARD.md`. |

---

## 4. Non-Standard Design & How Everything Works

FIT intentionally avoids silent black-box behavior common in generic training frameworks. Every stage exposes its mechanics:

### A. Data Cleaning & Thai Unicode Repair (`fit/data/cleaners/`)
Cleaners run as an ordered pipeline in `PipelineRunner`. All 16 built-in plugins are editable/reorderable in Workspace 2:
- **Thai Unicode Normalization (`thai_nfc`, `thai_tone_normalize`, `strip_zero_width`, `tis620_mojibake`):**
  - `thai_nfc`: Normalizes newlines (`\r\n` -> `\n`), applies Unicode NFC, and composes broken three-codepoint SARA AM sequences (`NIKHAHIT U+0E4D` + optional tone + `SARA AA U+0E32`) into canonical `tone + SARA AM (U+0E33)`.
  - `thai_tone_normalize`: Fixes logical typing errors (`double SARA E` -> `SARA AE`, tone mark typed before upper/lower vowel -> vowel then tone, `SARA AM + tone` -> `tone + SARA AM`, stacked duplicate tone marks/vowels).
  - `strip_zero_width`: Removes invisible HTML/copy-paste noise (`U+200B/200C/200D/2060/FEFF`, BiDi controls).
  - `tis620_mojibake`: Detects garbled Windows-1252/TIS-620/CP874 UTF-8 mojibake runs and replacement chars (`U+FFFD`).
- **Heuristic Quality Filters (`thai_heuristics`, `char_ngram_rep`, `english_gopher_fineweb`, `word_ngram_rep`):**
  - Thai has no spaces between words, so `thai_heuristics` uses non-whitespace Thai character counts, Thai common function-token affinity (not whitespace word tokenization), weighted gambling/SEO spam scoring, symbol ratios, and consecutive-char runs. `char_ngram_rep` strips whitespace and checks 12-char n-gram repetition, whereas `english_gopher_fineweb` and `word_ngram_rep` operate on English word rules.
- **Language Routing (`lid_router`):**
  - Routes each document (`th`, `en`, `mixed`, `other`) using either a local fastText binary (`backend: fasttext`) or FIT's zero-dependency Unicode script + stopword/affinity heuristic (`auto`/`heuristic`), and executes language-specific cleaner sub-pipelines (`routes`).
- **Disk-Backed Deduplication (`minhash_lsh`):**
  - Uses `shingle_mode: "auto"` (9-char whitespace-stripped shingles for Thai/mixed; 5-word shingles for English) stored in an **on-disk bounded SQLite LSH index** (strict `sqlite_cache_mb` RAM cap) rather than an unbounded in-memory Python dict. Supports optional `rehydrate_clusters` to retain controlled copies of high-frequency clusters.
- **Custom Safe Filters (`custom_regex_filter`, `custom_expr_filter`):**
  - Evaluated via a strict AST allowlist and ReDoS-timeout protection (`no eval`).

### B. Leakage-Free Holdout Partitioning (`fit/data/holdout.py`)
- Splitting happens **before** tokenizer training so the tokenizer never memorizes held-out validation text.
- Texts are hashed with a seeded SHA-256 into a temporary on-disk SQLite table (`split.db`), grouping identical strings together so exact duplicates can never leak across train/val even if deduplication is disabled.
- `mixed` documents route to the `code_switch` validation split. Validation volume is capped by `data.max_holdout_fraction` (default `0.10`).

### C. Script-Isolated Tokenizer & Tokenization Tax (`fit/data/tokenizer_lab.py`)
- **`bilingual_script_isolated` pre-tokenizer:** Uses Unicode script regex isolation so Thai runs, space-prefixed Latin runs, and 1–`N` digit chunks cannot merge across script boundaries (`cross_script_glue_token_count == 0`). Also supports `thai_native` and `gpt4_en`.
- **Byte-weighted Language Sampling:** When `language_sampling_weights` is set (e.g., `th: 0.55, en: 0.45`), FIT draws whole documents targeting that exact **UTF-8 byte share** rather than document count (important because Thai UTF-8 takes 3 bytes/char vs 1 byte/char in ASCII English).
- **Mod-16 Vocabulary Alignment:** Validated strictly for Blackwell Tensor Core & FP8 compatibility (`vocab_size % 16 == 0`).
- **Tokenization Tax Audit (`tax.json`):** Reports `chars_per_token`, `bytes_per_token`, `tokens_per_1k_chars`, `byte_fallback_pct`, Zipf distribution, and vocab script allocation percentages across validation splits.

### D. BOS-Aligned Best-Fit Sequence Packing (`fit/data/packer.py`)
- **`bos_best_fit`:** Every sequence starts at position 0 with `<|bos|>`. Segments (`[bos, *tokens, eos]`) are packed into bounded open bins (`max_open_bins`, `window_size`) using Best-Fit Decreasing without crossing sequence edges arbitrarily.
- **Oversized Documents:** Documents longer than `seq_len - 2` are losslessly chunked into multiple framed `[bos, chunk, eos]` segments so no text is silently truncated.
- **Zero Cross-Document Leakage:** Every `.bin` shard has a paired `fit.shard.idx.v1` JSONL `.idx` file tracking exact `(doc_id, source, lang, chunk, start, length)` spans. During training, `Trainer` constructs document IDs so:
  1. Attention uses a **block-diagonal causal mask** (`doc_i == doc_j`), preventing tokens in document B from attending to document A inside the same sequence.
  2. Cross-entropy loss masks document-boundary transition targets and padding tokens to `-100`.
- Also supports `concat_eos` as an alternative packer plugin.

### E. Modular Transformer & Explicit Precision (`fit/modeling/`)
- **Zero `torch.autocast` Magic:** Weight casting and compute precision (`bfloat16` or `float32`) use explicit tensor dtypes (`COMPUTE_DTYPE`), while sensitive reductions (`RMSNorm`, `LayerNorm`, `DynamicTanh`, `RoPE` / `YaRN` trig caches, `z_loss`, and softmax/attention logits before scaling) execute strictly in **FP32**.
- **Architectural Variants:** Swap `rmsnorm` / `layernorm` / `dynamic_tanh` (DyT normalization-free layer), `pre` vs `olmo2_reordered` norm placement, `rope` vs `yarn_rope`, `swiglu` / `geglu` / `relu2`, `qk_norm`, `tie_embeddings`, and `depth_scaled` / `gpt2` / `mup` initialization in Workspace 4.
- **Kernel Dispatch (`fit/modeling/kernels.py`):** Explicitly selects `liger_cute`, `liger_cutile`, `torchao_float8`, `torchao_mxfp8`, `chunked_torch`, or `eager`. If optional packages (`liger-kernel`, `torchao`, `bitsandbytes`) are missing or hardware lacks FP8, FIT surfaces exact active vs fallback status rather than pretending kernels ran.

### F. Hybrid Optimizers, QK-Clip & WSD Schedule (`fit/optim/`)
- **`HybridOptimizer` Router:** Automatically separates parameters into two groups:
  - **`matrix_2d` (hidden 2D linear weights):** Defaults to **`NorMuon`** (also supports `muon`, `adamw`, `adamw_8bit`, `lion`). `NorMuon` orthogonalizes 2D momentum updates via 5-step **Polar Express** (or **Newton-Schulz**) in FP32, applies per-neuron adaptive variance scaling, optional `cautious_wd`, optional width-auto-scaling (`width_auto_scale`), and **`apply_qk_clip`** (MuP/Moonshot-style attention Q/K projection rescaling if max attention logits exceed `tau`).
  - **`other_params` (embeddings, 1D norms, scalars):** Routed to `adamw`, `adamw_8bit`, or `lion`.
- **`WSDSchedule` (Warmup-Stable-Decay):** Supports branching a completed or paused checkpoint into a dedicated cooldown curve (`cosine` or `linear`) without re-running the stable phase.

### G. Process-Isolated Runtime, Live Progress/ETA, Telemetry & Replay (`fit/runtime/`, `fit/server/`)
- **Detached Workers & Live ETA:** Corpus inspection, dataset copy, data preparation, hardware probing, training, JSONL benchmarks, model surgery, and exports all run in detached OS worker processes reporting live stage, current activity, throughput, elapsed time, and ETA via `status.json` and WebSocket `jobs` envelopes (with graceful checkpoint pause / stop via `POST /api/jobs/{job_id}/cancel`). Closing the browser or disconnecting WebSockets never interrupts work.
- **Tier 0–3 Telemetry:**
  - `T0`: Loss, Z-loss, Tok/s, MFU%, step timing breakdown, VRAM/GPU temp/power.
  - `T1`: Component grad norms, gradient clip rate, NorMuon ortho residual, per-layer Update-to-Weight Ratio (UWR).
  - `T2`: Eager mechanistic forward probes (attention max-logit matrix `LxH`, attention entropy `LxH`, residual & MLP RMS, activation kurtosis & outlier ratio, ReLU2/MLP sparsity, layer cosine similarity).
  - `T3` & **Flight Recorder:** Keeps a ring buffer of recent batch shard coordinates; on spike (`loss > ema + sigma * std`) or consecutive NaNs, rolls back to the last good checkpoint, captures decoded text + per-token loss to `incidents` in `fit.db`, and lets you click **Replay Eager** in Mission Control for root-cause inspection.

### H. Model Surgery, Export & Extending via `fit.plugins`
- **Model Surgery (`fit/modeling/surgery.py`):**
  - `depth_upscale` (`DUS`): Solar-style cloning of interior layers with provenance metadata.
  - `vocab_resize`: Resizes embeddings cleanly with mean-init while preserving mod-16 alignment.
  - `cpt_load`: Imports FIT checkpoints or external HuggingFace `safetensors` models for continual pretraining.
- **External Python Plugins:** Register custom implementations across any of the 12 registries (`cleaner`, `tokenizer`, `pretokenizer`, `packer`, `norm`, `pos_emb`, `attention`, `mlp`, `optimizer`, `schedule`, `kernel`, `surgery`) using the `fit.plugins` Python entry point group. Check all active built-in + custom plugins anytime inside **10. Program Guide -> Plugin Registry Explorer** or `uv run fit plugins`.

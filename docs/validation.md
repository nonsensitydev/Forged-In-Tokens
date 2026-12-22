# Validation Integrity & Leak-Free Holdout in FIT

FIT enforces durable, content-addressed holdout exclusion and cryptographic artifact binding across **base pretraining**, **continued training (CPT / cooldown / resume)**, **packed shards**, and **Direct Parquet Streaming**.

## Why This Matters (Audit Summary)

Prior to this architecture, several real contamination vectors existed—primarily in Direct Parquet Streaming and cross-stage reuse:

1. **Unfiltered Streaming Training (`StreamingParquetLoader`)**: `prepare(until="tokenizer_streaming")` wrote `val_*.bin` inside the tokenizer artifact directory without persisting any exclusion index. `StreamingParquetLoader` then trained directly on the same `.parquet` files across epochs, feeding held-out validation documents straight into gradient updates.
2. **Duplicate Leakage During Streaming Tokenizer Prep**: Online probabilistic holdout selection (`cnt >= 2`, `val_per_split == 0`, and byte-cap cutoffs) allowed duplicate documents to leak into tokenizer training whenever an earlier or post-cap copy of a held-out text appeared in the stream.
3. **Canonical Unicode Variants**: Hashing raw UTF-8 bytes allowed canonically equivalent Unicode variants (NFC vs NFD, CRLF vs LF, BOM/zero-width characters, or decomposed Thai SARA AM / misordered tone marks) to split across train and validation.
4. **Unbound Validation, Tokenizer, and Cleaner Pipelines**:
   - `_find_latest_tokenizer` could pair a newer tokenizer with an unrelated older pack directory's `val_*.bin`.
   - Changing or bypassing `data.cleaners` in streaming mode could transform a raw document differently than validation prep, bypassing cleaned-text checks and invalidating `val_bpb`.
   - Resumed checkpoints did not record or verify the bound tokenizer, validation shards, cleaner pipeline, or holdout exclusion filter.

## Architecture

### 1. Canonical Unicode Fingerprinting (`fit.holdout.canonical.v1`)

Implemented in [`fit/data/holdout.py`](../fit/data/holdout.py), `canonicalize_text()` normalizes text into a deterministic, idempotent canonical Unicode form before hashing:

- Normalizes line endings (`\r\n`, `\r` -> `\n`).
- Strips invisible zero-width and BOM characters (`U+200B`, `U+200C`, `U+200D`, `U+2060`, `U+FEFF`).
- Applies Unicode **NFC** composition (`unicodedata.normalize("NFC", text)`).
- Repairs Thai canonical equivalents: decomposed SARA AM (`\u0E4D\u0E32` -> `\u0E33`), SARA AM + tone mark order, and tone-before-vowel order.
- Trims leading/trailing whitespace.

Two digests are derived from `canonicalize_text(text)`:
- `canonical_text_digest(text)`: 32-byte SHA-256 (`fit.holdout.canonical.v1\0` + UTF-8 canonical text), independent of file path, source name, row index, or seed.
- `holdout_rank(text, seed)`: 32-byte SHA-256 (`<seed>\0` + UTF-8 canonical text) for deterministic split ranking.

### 2. Durable, Bounded-Memory Exclusion Artifact (`holdout_filter.bin`)

Both `clean`/`pack` and `tokenizer_streaming` emit a bit-exact sorted binary file `holdout_filter.bin` (`FITHOLD1` header + sorted unique 32-byte **cleaned** canonical digests + sorted unique 32-byte **raw** pre-clean canonical digests):

- **Deterministic**: Bit-exact identical across repeated runs (compatible with `Lineage` content-addressed manifests and `fit verify`).
- **Bounded Memory**: `HoldoutFilter` loads small sets (`<= 65,536` digests, `~2 MiB`) into a `frozenset` for O(1) lookup and automatically switches to read-only `mmap` binary search (`O(log N)`, O(1) heap RAM) for larger sets.
- **Dual Defense (Raw + Cleaned)**: Recording both raw (pre-clean) and cleaned (post-clean) canonical digests blocks held-out documents both before cleaners run and after cleaners normalize distinct raw inputs into the same cleaned text.

### 3. Validation Binding Manifest (`validation_binding.json`)

Every newly built `tokenizer_streaming` and `pack` artifact writes `validation_binding.json` (`fit.validation_binding.v1`) cryptographically binding:

- `tokenizer_sha256` (exact `tokenizer.json` digest)
- `holdout_filter_file` and `holdout_filter_sha256` (`holdout_filter.bin`)
- `validation_shards` (exact SHA-256 of every `val_*.bin` and `val_*.idx`)
- `cleaner_fingerprint` (SHA-256 of normalized enabled stateless cleaners with resolved defaults + `language_preset`)
- `skipped_stateful_cleaners` (e.g., `["minhash_lsh"]`)
- `parent_holdout_filter_sha256s` (for continued training chains)

Because `Lineage.publish()` hashes every output file into `manifest.json`, `fit verify` and `POST /api/projects/verify` automatically verify `holdout_filter.bin` and `validation_binding.json`.

## Pipeline & Runtime Guarantees

### Direct Parquet Streaming (`tokenizer_streaming` + `StreamingParquetLoader`)

1. **Single-Pass Bounded-Memory Holdout (`StreamingHoldoutSelector`)**:
   - Maintains a byte-bounded holdout heap per configured `val_splits` entry and a monotonically non-increasing `rank_cutoff`.
   - Any canonical text rejected or evicted lowers `rank_cutoff <= evicted.rank`, making it mathematically impossible for a document yielded to tokenizer training to later enter or remain in the final held-out set—even with arbitrary duplicates across files, sources, or Unicode variants.
   - `val_docs` is finalized before BPE/Unigram training; `holdout_filter.bin` and `validation_binding.json` are written alongside `tokenizer.json` and `val_*.bin`.
2. **Training Exclusion (`StreamingParquetLoader`)**:
   - Checks `holdout_filter.is_raw_excluded(raw_text)` before cleaning and `holdout_filter.is_cleaned_excluded(clean_doc.text)` after cleaning.
   - The holdout filter is permanent across **all epochs** (never cleared on epoch rollover), **all sources/files**, **all duplicates**, and **pause/resume**.

### Packed Mode (`clean` -> `tokenizer` -> `pack`)

- `holdout.partition()` groups documents by canonical Unicode rank using disk-backed SQLite, writes `holdout_filter.bin` into `clean`, and guarantees all canonically equivalent duplicates stay in a single split.
- `tokenizer` and `pack` apply defense-in-depth filtering of `train.jsonl` against `clean/holdout_filter.bin`.
- `pack` copies `holdout_filter.bin` into the `pack` artifact directory and writes `validation_binding.json`, making packed validation self-contained (even if `clean/train.jsonl` is later pruned for disk reclamation) and safely reusable as a bound validation set for continued streaming training.

### Continued Training & Resume

- **Checkpoints (`trainer_state.json`)** record `validation_binding` (tokenizer SHA-256, binding SHA-256, holdout filter path & SHA-256, cleaner fingerprint) and `loader_state` records `holdout_filter_sha256`, `cleaner_fingerprint`, and `sources_fingerprint`.
- **Resume / Cooldown**: `Trainer._load_checkpoint()` fails closed if tokenizer, validation binding, holdout filter, or cleaner pipeline changed since checkpoint creation.
- **Continued Pretraining (CPT / Stage 2)**:
  - `prepare(..., exclude_holdout=...)` accepts one or more existing `holdout_filter.bin` files (or artifact dirs) and automatically discovers any bound holdout filter from `experiment.parent_checkpoint`.
  - Parent holdout digests are excluded from Stage 2 train splits & tokenizer training and merged into Stage 2's `holdout_filter.bin`.
  - In `Trainer` (`streaming_parquet` mode), any holdout filter bound to `experiment.parent_checkpoint` is automatically composed with the active validation filter via `CompositeHoldoutFilter`.

## Fail-Closed Policy & Legacy Rebuild Guidance

FIT refuses to run misleading direct validation against unsafe legacy artifacts:

| Condition | Behavior | How to Fix |
| :--- | :--- | :--- |
| Legacy `tokenizer_streaming` or `pack` artifact used in `streaming_parquet` mode (missing `validation_binding.json` / `holdout_filter.bin`) | **Fail closed** (`ValueError`) | Rebuild with `prepare(until="tokenizer_streaming")` (Data & Parquet Lab -> Direct Streaming) or `prepare(until="pack")`. |
| `streaming_parquet` run with `eval_val_splits` configured but no bound validation dir | **Fail closed** (`ValueError`) | Run `prepare(until="tokenizer_streaming")` or explicitly set `telemetry_and_watchdog.eval_val_splits: []` for unvalidated training. |
| Resuming a legacy `streaming_parquet` checkpoint (no `validation_binding` in `trainer_state.json`) with validation enabled | **Fail closed** (`ValueError`) | Legacy streaming weights may already have trained on held-out val docs; rebuild artifacts and start a fresh run (or set `eval_val_splits: []`). |
| Cleaner pipeline changed or bypassed (`cleaners: []`) vs validation artifact in `streaming_parquet` mode | **Fail closed** (`ValueError`) | Restore matching `data.cleaners` / `presets.language` or rebuild via `prepare(until="tokenizer_streaming")`. |
| Tokenizer or `val_*.bin` / `holdout_filter.bin` digest mismatch | **Fail closed** (`ValueError`) | Pair the matching tokenizer/artifact or re-run `prepare`. |

Existing legacy **packed** runs (`data_mode="packed"`) remain readable because packed `shard_*.bin` and `val_*.bin` were segregated at `clean` time; however, tokenizer mismatches against `manifest.json` still fail closed, and reusing a legacy packed directory in `streaming_parquet` mode fails closed until repacked.

## Known Limitations

- **Near-Duplicate Dedup (`minhash_lsh`) in Streaming Mode**: `minhash_lsh` is stateful and disk-backed, so it is stripped in zero-disk `streaming_parquet` mode. `holdout_filter.bin` guarantees 100% exclusion of exact, raw, and canonically equivalent Unicode duplicates across all sources and epochs, but cannot detect fuzzy near-duplicates (e.g., documents differing by a paragraph with Jaccard ~0.85) without a full LSH index. Use `prepare(until="pack")` with `minhash_lsh` enabled when fuzzy near-duplicate removal is required.
- **Substring / Partial Overlap**: Exclusion operates at the cleaned and raw document level (matching how FIT partitions train/val documents). Substring overlap between distinct documents is not filtered.
- **Unmodified Existing User Artifacts**: Rebuilding is explicit; FIT never mutates or deletes existing user projects, checkpoints, or source Parquet files.

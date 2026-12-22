# Conversational Post-Training (`fit.posttrain`)

FIT provides an end-to-end conversational post-training engine built directly on top of `DecoderOnlyLM`, existing FIT project checkpoints, and detached OS-process workers:

- **Assistant-only Supervised Fine-Tuning (SFT)**
- **Preference Direct Preference Optimization (DPO)** with a frozen reference model
- **Non-destructive checkpoint branching** (never overwrites parent checkpoints)
- **Fixed-vocabulary chat templates** (configurable headers + real BOS/EOS, no embedding resize)
- **Exact token-level loss mask preview**
- **Strict train/validation content separation**
- **Real multi-turn chat generation and shared-seed checkpoint comparison**

---

## 1. Input JSONL Formats (UTF-8)

### SFT (`{messages: [...]}`)

Each line must be a valid UTF-8 JSON object with a non-empty `messages` array containing at least one non-empty `assistant` turn:

```json
{"messages": [{"role": "system", "content": "คุณเป็นผู้ช่วยที่ตอบกระชับ"}, {"role": "user", "content": "สวัสดีครับ"}, {"role": "assistant", "content": "สวัสดีครับ ยินดีที่ได้ช่วยครับ"}]}
```

Allowed roles: `system`, `user`, `assistant`. Multi-turn conversations are supported natively; every `assistant` turn is supervised and terminated with the tokenizer's real EOS token ID.

### DPO (`{messages: [...], chosen: str, rejected: str}`)

Each line must be a valid UTF-8 JSON object where:

- `messages` is a non-empty prompt conversation **ending with `role == "user"`** (optional preceding `system` / multi-turn history allowed).
- `chosen` and `rejected` are non-empty, non-identical strings.

```json
{"messages": [{"role": "user", "content": "สรุปข้อดีของการนอนหลับสั้นๆ"}], "chosen": "การนอนหลับช่วยฟื้นฟูสมองและความจำครับ", "rejected": "ไม่รู้ครับ"}
```

### Validation Content Separation

When `validation_path` is provided, FIT enforces strict separation before launching SFT or DPO:

1. Rejects identical resolved file paths (`train_path == validation_path`).
2. Normalizes text (Unicode NFC + whitespace collapse) and rejects any exact example overlap (`content_hash`).
3. Rejects any prompt-level overlap (`prompt_hash` over user/system turns) between training and validation splits.

API endpoints return HTTP `409 Conflict` (`DataLeakageError`) if overlap is detected.

---

## 2. Chat Templates & Exact Loss Masking (No Vocab Resize)

FIT pretrained checkpoints (such as 32,768-vocab Thai base models with special tokens `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|unk|>`) do not require adding new special tokens or resizing `embed_tokens` / `lm_head`.

Instead, `ChatTemplateConfig` renders plain-text role headers tokenized with the existing project tokenizer:

- `system_header` (default `"System:\n"`, Thai preset `"ระบบ:\n"`)
- `user_header` (default `"User:\n"`, Thai preset `"ผู้ใช้:\n"`)
- `assistant_header` (default `"Assistant:\n"`, Thai preset `"ผู้ช่วย:\n"`)
- `turn_separator` (default `"\n"`)
- `add_bos` (default `true` — prepends real `bos_id`)
- `append_eos_to_assistant` (default `true` — appends real `eos_id` after every assistant turn)

### Exact Target Masking Invariant

In causal next-token prediction (`input_ids = seq[:-1]`, `targets = seq[1:]`):

- **Supervised (`targets[i-1] = seq[i]`)**: ONLY assistant turn content tokens and the terminating real EOS token ID.
- **Masked (`targets[i-1] = -100`)**: BOS, `system_header`, system content, `user_header`, user content, `turn_separator`, `assistant_header`, and right-padding tokens (`doc_ids = -1`).

The `/api/posttrain/template/preview` endpoint uses the exact same `render_conversation` function as SFT training so the token-by-token mask preview matches training targets 1:1.

---

## 3. Checkpoint Branching & Lineage

Every SFT or DPO run:

1. Resolves its parent checkpoint from `fit.db` or disk (`model.pt` + `config.resolved.yaml`).
2. Allocates a brand-new `run_id` (`sft_<hex>` or `dpo_<hex>`) and writes atomic checkpoints to `<checkpoints_dir>/<run_id>/step_XXXXXXXX/`.
3. Asserts the output directory never equals or overlaps the parent checkpoint directory.
4. Writes standard FIT checkpoint files (`model.pt`, `config.resolved.yaml`, `trainer_state.json`) plus `posttrain_meta.json` (recording stage, parent/reference checkpoint lineage, chat template, hyperparameters, and metrics).
5. Registers the new run and branched checkpoint(s) in `fit.db` with `parent_id` pointing to the parent checkpoint, making post-trained checkpoints compatible with existing FIT Export (HF/GGUF) and Lineage DAG tools.

---

## 4. API Reference (`/api/posttrain`)

All endpoints accept an optional `project_dir` (query param or JSON field) and fall back to the server's active FIT project when omitted.

| Method & Path | Purpose |
| --- | --- |
| `GET /api/posttrain/overview` | Project metadata, tokenizer special IDs, template presets, checkpoints, posttrain jobs, saved comparisons |
| `GET /api/posttrain/checkpoints` | List all pretrained, SFT, and DPO checkpoints with lineage metadata |
| `POST /api/posttrain/dataset/validate` | Validate SFT/DPO UTF-8 JSONL schema and audit train/validation content separation |
| `POST /api/posttrain/template/preview` | Render exact token-by-token loss mask from dataset row or inline messages |
| `POST /api/posttrain/sft/launch` | Validate separation and launch detached `posttrain_sft` worker (or sync with `async_job=false`) |
| `POST /api/posttrain/dpo/launch` | Validate separation and launch detached `posttrain_dpo` worker with frozen reference |
| `GET /api/posttrain/jobs` | List persisted post-training worker jobs with live progress and optional scalar history |
| `GET /api/posttrain/jobs/{job_id}` | Detailed status, progress, worker logs, and SQLite scalar metrics for a job |
| `POST /api/posttrain/jobs/{job_id}/cancel` | Graceful cancellation via `control.json` (`force=false`) or immediate termination (`force=true`) |
| `POST /api/posttrain/chat/generate` | Multi-turn conversational generation with real EOS and turn-header stop guards |
| `POST /api/posttrain/eval/compare` | Side-by-side generation across 2+ checkpoints on identical prompts and seeds (persisted under `posttrain/comparisons/`) |
| `GET /api/posttrain/eval/comparisons` | List persisted comparison reports |

---

## 5. Detached Workers, Progress, Cancellation & Persistence

Post-training jobs execute via `fit.workers.runner` (`posttrain_sft`, `posttrain_dpo`, `posttrain_compare`) under `WorkerSupervisor`:

- State is persisted atomically to `<project_dir>/jobs/<job_id>/status.json`, `worker.log.jsonl`, and `events.jsonl`.
- Scalar metrics (`sft_loss`, `val_loss`, `dpo_loss`, `reward_margin`, `reward_accuracy`, `lr`, `grad_norm`) are written to `fit.db` and `<project_dir>/runs/<run_id>/metrics.jsonl`.
- Graceful cancellation writes `control.json` (`{"action": "cancel"}`); the worker finishes the active step, saves a branched checkpoint if at least one step completed, and exits with `status = "cancelled"`.

---

## 6. Current Limitations

- **Parameter-efficient adapters supported**: SFT and DPO support full-parameter AdamW as well as LoRA and NF4 QLoRA adapters (see [model-tuning.md](./model-tuning.md) for adapter presets, script gates, and merge controls).
- **Single-device execution**: Runs on a single CUDA GPU or CPU; multi-GPU DDP/FSDP is not supported.
- **DPO memory footprint**: Live frozen-reference DPO holds both policy and reference copies in memory. Enable `precompute_ref_logprobs: true` to precompute reference sequence log-probabilities and release the reference model before policy updates.
- **KV-cache decoding enabled by default**: `DecoderOnlyLM.generate` uses incremental KV-cache decoding (supporting GQA/MQA, RoPE offsets, sliding windows, looped/gated passes, and script-control logit gates) and keeps `use_cache=False` as a fallback/debug flag.
- **Fixed vocabulary**: Because embeddings are never resized, chat templates rely on existing vocabulary headers plus real BOS/EOS tokens rather than newly added chat special tokens.

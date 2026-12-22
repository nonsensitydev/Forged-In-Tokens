# Thai 470M hybrid training

Open **System & Docs → Cloud Fleet & Keys** (or **Hybrid Training**) in a freshly started FIT instance. The page follows the selected FIT machine. By default FIT stores hybrid experiments under `<projects_root>/thai470` (or `FIT_HYBRID_ROOT` when set), and reads corpora from `<projects_root>/datasets/thai_corpus` (or `FIT_THAI_CORPUS` when set). Set those environment variables before starting FIT to change defaults on Windows or Linux. One directory contains one experiment. Saving settings writes `cloud.json` there, without contacting a provider. Never put tokens in the destination field.

## Model

The [recipe](../configs/thai470.yaml) overrides the Thai and dense presets. The training entry point uses AdamW with FP32 parameters and moments, BF16 compute, betas 0.9 and 0.95, weight decay 0.1 for matrices, gradient clipping at 1 and peak learning rate 0.0003. The optimizer in the general FIT workbench is independent of this runner.

| Component | Configuration | Parameters |
|---|---|---:|
| Tied token table | 32,768 × 1,280 | 41,943,040 |
| Attention | 24 layers, 20 query heads, 5 KV heads, width 64 | 98,304,000 |
| SwiGLU | 24 layers, 3 matrices per layer, hidden width 3,584 | 330,301,440 |
| Pre-RMSNorm and final RMSNorm | 49 vectors | 62,720 |
| **Total** | RoPE base 500,000, context 2,048 | **470,611,200** |

## Local work

You can launch tokenizer, shard preparation, smoke/cooldown training, and cloud upload directly from **Cloud Fleet & Keys → Hybrid Pipeline Jobs** (detached `WorkerSupervisor` jobs with live logs and graceful `Save & Stop` via `control.json`), or run the equivalent CLI commands below. Only one process should write to each output directory. The full pack and the smoke test use separate folders and can run concurrently.

```bash
# Optional environment overrides (defaults use pathlib under FIT projects_root)
export FIT_THAI_CORPUS="/data/thai_corpus"
export FIT_HYBRID_ROOT="/data/fit/thai470"
export CUDA_VISIBLE_DEVICES=0

# Only for a fresh experiment. Reuse the saved tokenizer on restart.
python -m fit.hybrid.tokenizer --root "$FIT_THAI_CORPUS" --out "$FIT_HYBRID_ROOT/thai-unicode"
python -m fit.hybrid.prepare --root "$FIT_THAI_CORPUS" --out "$FIT_HYBRID_ROOT/pilot" --tokenizer "$FIT_HYBRID_ROOT/thai-unicode/tokenizer.json" --smoke

# Re-run either of these commands after its process has stopped.
python -m fit.hybrid.train --phase smoke --data "$FIT_HYBRID_ROOT/pilot" --run "$FIT_HYBRID_ROOT/smoke" --device cuda:0 --resume
python -m fit.hybrid.prepare --root "$FIT_THAI_CORPUS" --out "$FIT_HYBRID_ROOT/bulk" --tokenizer "$FIT_HYBRID_ROOT/thai-unicode/tokenizer.json"
```

The tokenizer learns from a 128 MB training-only sample. It isolates Thai script runs and falls back to bytes on unseen characters. The built-in word probe is a small regression check. Compare a held-out sample too. An individual byte token may decode to a replacement character while the entire string still round-trips.

Input files stay read-only. The primary sources are Thai FineWeb2, Thai Wikipedia, WangchanLion curated, ThaiSum, PRD news, Blognone, ThaiLaw and financial text. If they run out, the full pack can read the local Thai CulturaX JSON lines. Review source terms before any transfer. Heuristics check script share, language score where present, length, symbol diversity, spam and repetition. The strict cooldown selection favors longer, Thai-heavy documents. It does not verify factual accuracy or provide a separate synthetic textbook corpus.

A canonical document hash keeps validation separate. SQLite records exact duplicates across sources and saves input offsets, the scheduling slot, rolling buffers and completed shard hashes. This does not detect paraphrases or repeated passages inside other documents. Keep local-only.sqlite with the pack. The data stream contains BOS, content and EOS with continuous causal attention across boundaries. Each little-endian uint16 shard includes a final lookahead label. An optimizer checkpoint binds to the manifest digest, split, shard, offset and next prediction position.

The smoke model starts fresh. The first update is saved and the second replayed, comparing weights, optimizer tensors, loss, norm and cursor. Passing requires at least 50M training tokens, finite valid gradient norms and lower average loss in the final window. The target is 3,072 steps of 16,384 tokens. The bulk model starts from scratch with its own 300M-token warmup, avoiding double training the pilot. Keep the smoke and bulk runs separate. To pause a runner, create an empty STOP file in its run directory. Wait for checkpoint completion and remove STOP before restart.

## Choose a destination

Install the storage clients locally with `uv pip install -r requirements-cloud.txt`. In **Hybrid Training** choose a stack, an existing destination and session hours. Click **Save cloud settings**.

- **PyTorch/XLA** shares the model definition with local training. **JAX/Flax** uses a JIT-compiled decoder with the same FIT weight names, a fixed gradient accumulation scan and rematerialized layers. Keep the selected stack, batch, model recipe, checkout and tokenizer fixed when resuming.
- **Google Cloud Storage** uses an existing bucket with public access prevention explicitly enforced. Enter bucket/folder. Use Application Default Credentials with bucket metadata and object access.
- **Private Hugging Face dataset** uses an existing private dataset. Enter owner/dataset or owner/dataset/folder. Supply HF_TOKEN to the process through a secure environment or secret store. The run needs write access. Account for dataset history, storage quotas and request limits.

Use a dedicated prefix with a single writer. The upload checks the pilot and full inventory before provider access. It sends only packed training shards, the tokenizer, manifest metadata and settings. Shards are reversible representations of text. Treat them as sensitive. Local validation and cooldown files, source documents, the deduplication index and credentials are excluded. Repeating the upload to refresh the plan skips an identical published inventory.

```powershell
python -m fit.hybrid.cloud upload --root $r
```

## Bulk pretraining

The intended cloud environment is a single Colab v6e-1 with a clone of the tested code revision, FIT dependencies, the selected storage client and a compatible TPU runtime for the chosen stack. A notebook is deferred until the packing and stability checks both pass. Use the command displayed by the UI in that environment. Examples below assume a GCS location. Substitute hf://owner/dataset/folder for the private Hub option.

```text
python -m fit.hybrid.cloud train --storage gs://bucket/folder
python -m fit.hybrid.cloud export --storage gs://bucket/folder
```

The first command resumes automatically. The second exports from the latest saved step if ending stable training early. Reaching the full target exports automatically. The remote runner prefetches training shards into disposable local storage and validates SHA-256 before use. Keep checkpoint storage separate from ephemeral runtime storage. Budget for two approximately 5.65 GB remote checkpoint slots, temporary files and the BF16 export. Each checkpoint replaces the inactive slot first and publishes the pointer last. Saving every 40 minutes limits lost work to the interval plus transfer time under normal conditions. Provider version history can consume additional storage.

The production batch is 64 × 2,048 tokens per update with a fixed microbatch of one. The last partial update is omitted. The 18.5B-token target requires 114,198–122,355 sustained tokens/s in 45–42 hours including compilation, data and checkpoint overhead. Monitor actual throughput and the billed rate. A per-session training timer does not disconnect the runtime or cap charges. Keep 20–30 units in reserve. End at a saved stable step if necessary. TPU execution speed, memory fit and compilation behavior need hardware verification.

For a separately provisioned trusted CUDA host such as Vast.ai, use a fresh destination with the same commands and add --gpu to both. FIT Server can also manage independent GPU jobs over an authenticated connection. FIT does not rent instances or configure billing.

## Cooldown, full SFT and evaluation

Return to the local machine. Download the exported weights, run decay on the reserved local data and import into a new FIT project. The BF16 safetensors use native FIT keys. The cooldown creates fresh FP32 AdamW moments, decreasing the learning rate linearly to 10% of peak. A resumed cooldown restores its own optimizer. Do not point the import at an existing project.

```powershell
python -m fit.hybrid.storage download --root $r --storage gs://bucket/folder
python -m fit.hybrid.train --phase cooldown --base "$r\base" --data "$r\bulk" --run "$r\decay" --resume
python -m fit.hybrid.local --project "$r\chat" import --source "$r\decay\export"

$c = "$d\fit_chat_th_v1\ready"
fit finetune "$c\train.jsonl" --project "$r\chat" --validation "$c\validation.jsonl" --device cuda:0 --template thai_chat --batch-size 1 --epochs 1 --learning-rate 0.00001
python -m fit.hybrid.local --project "$r\chat" eval --validation "$c\validation.jsonl"
```

Alternatively open the imported chat project in **SFT Training**, review the dataset and assistant loss mask, then start full-parameter SFT from the imported base. The evaluation command reports assistant-token perplexity and two Thai follow-up dialogues in thai-eval.json. Pass --checkpoint to select a specific checkpoint. Compare answers for Thai fluency, factuality and recall of previous turns. A falling training loss alone does not establish that the model can converse.


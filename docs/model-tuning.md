# Choosing a training method

Start with the change you need. Keep a copy of the original checkpoint and test the same prompts before and after each experiment.

| Goal | Where to start | What to check |
| --- | --- | --- |
| Better Thai, tone or chat format | SFT Training → LoRA or QLoRA | Natural replies, Thai facts, language switches, English names and code |
| Prefer one of two correct styles | SFT Training → DPO after SFT | Blind comparisons on unseen prompts |
| Reuse layers for extra computation | Model & Config → Two gated passes, or Model Tuning → Loop & MTP | Validation loss, answer quality and time per reply |
| Teach the model to predict farther ahead | Two-token prediction | Next-token loss on identical held-out data and memory cost |
| Fit a smaller deployment budget | Test compression on a copy | Memory, speed and quality in the intended runtime |

## Thai adaptation on a single GPU

1. Open **Model Tuning → Import Model**, select a compatible repository or local directory and check its detected dimensions. Use original floating-point safetensors. FIT can quantize supported projections as it loads them. A remote import downloads weight files into the Hugging Face cache.
2. In **SFT Training**, choose that imported checkpoint as the parent. Select separate training and validation JSONL files. Include natural multi-turn conversations, checked facts, technical terms, and requests for another language. Keep prompts out of the validation set if they already appear in training.
3. Choose **Apply Thai QLoRA preset**. This sets rank 16, alpha 32, dropout 0.05, NF4 blocks of 64, one 512-token example per batch, eight accumulation steps, learning rate 0.0001 and one epoch. It saves an adapter. When the default system prompt is blank it adds an editable Thai fallback for examples without a system message. It never selects or downloads training data.
4. Check the mask preview. Only the assistant answer and its end marker should count. Automatic mode recognizes ChatML markers and uses a masked empty thinking prefix when the tokenizer declares those tokens. Other tokenizers fall back to FIT headers. Check the model's expected format and choose custom headers when necessary.
5. Start with a short run, for example 20 steps. Check GPU memory and held-out replies before committing to a full epoch. If memory is tight, close other GPU workloads and shorten examples and sequence length together. Keep **Merge on save** off. Retain the original parent files for reloading.
6. Compare the adapter and parent with identical prompts. For example, try “บอกวิธีเดินทางจากกรุงเทพฯ ไปเชียงใหม่สองวิธี”, then “วิธีไหนเหมาะกับคนที่มีเวลาน้อย”, followed by “Now summarize in English.” Test copied names and code as well. The NF4 label identifies quantized chat previews.

### Optional script control

If replies repeatedly switch to an unwanted writing system, try **Discourage unwanted scripts** on a separate training run. Select only the scripts involved. For example, Han also covers Japanese kanji and many names. The learned gate subtracts up to four logit units from matching whole tokens depending on the hidden state. Partial byte tokens and mixed tokens can still produce those characters. This is a soft preference. Keep it off for the first run.

This design is inspired by the [OpenThai 2.2 model card](https://huggingface.co/iapp/OpenThai2.2-Qwen4-35b-a3b). FIT uses your own data and settings. The gate is saved in FIT checkpoints and adapters. Keep using FIT for gated inference. A standard external model runtime would also need the gate implementation.

## Repeating layers and predicting future tokens

For a new model use **Model & Config → Looped Transformer & Multi-Token Prediction**. Save the configuration. Check the saved settings in **Mission Control** before starting a fresh run. Compare **Standard**, **Two gated passes** and **Two-token prediction** separately before trying both together.

- A second pass shares the same layers. Its zero-initialized gate starts at zero influence. Training can change that influence. Even a small learned influence costs a whole extra pass. More passes may worsen fluency or increase repetition.
- Two-token prediction adds one head to the ordinary next-token objective. The experiment preset uses a weight of 0.1. Training loss includes the weighted auxiliary loss. Compare **next_token_loss** and held-out scores across experiments. Ordinary chat still decodes one token at a time.
- For an existing compatible model, use **Model Tuning → Loop & MTP**. Choose gated passes or an extra head, give it representative chat or plain-text JSONL and set training steps. Zero steps only converts the structure. Validation accepts a separate file in the same format and reports final next-token loss. Recheck quality after any architecture change.
- For the separate hybrid pipeline set the same model keys in the local smoke recipe. The cloud plan carries the loop and MTP differences from the verified smoke export. Default cooldown inherits these settings from the exported base. Unsupported changes to the standard hybrid architecture fail before upload.

## Supported text backbones

FIT uses the checkpoint configuration to select a verified implementation. Standard FIT and supported dense Llama, Mistral, Qwen2 and Qwen3 models use the existing loader. Dense Qwen3.5 uses the built-in Transformers hybrid text decoder. The vision tower, audio, mixture-of-experts variants and prequantized releases are outside this path. The script gate, adapter targets and training settings are independent of the repository name.

[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) has a [published prediction head](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/model.safetensors.index.json). Select two predictions when you want to load it for adaptation. Ordinary Thai QLoRA can leave it off. The large input and output tables remain in floating point. A 16 GB GPU may need shorter examples, and a full-weight merge can exceed available memory.

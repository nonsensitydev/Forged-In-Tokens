# From a Thai base model to a chat assistant

On Windows, double-click **Open FIT Studio.cmd**. On Linux, run `./open-fit-studio.sh`. Pass a project directory (or drag and drop it onto `Open FIT Studio.cmd`) to open that project directly. The command-line equivalent is `fit studio --project PATH`.

## Run the first experiment

1. Open **SFT Training → Datasets**. Select **Thai conversation starter**. Read several conversations with the arrows. Source information and split counts are on the left.
2. Choose **Template & mask**. For a Thai project the default headers are ระบบ, ผู้ใช้ and ผู้ช่วย. FIT uses the existing tokenizer and scores the assistant response plus its end token. User words provide context. Check that long answers fit the context window.
3. Choose **SFT & DPO → Assistant-only SFT**. Select your pretrained checkpoint. Test a short run by setting Max steps to 5. For a full epoch, clear Max steps. Review the planned checkpoint count and available storage. The new branch keeps the parent weights intact.
4. Track **Jobs**. Open **Chat & compare** and select the new checkpoint. Try a question, a follow-up that depends on the first answer and an unrelated topic. Compare the base and tuned checkpoints using the same unseen questions. A small test proves the pipeline works. It cannot establish factual accuracy or conversational quality.
5. For preference optimization, prepare two different answers to each prompt and select DPO. Start from a supervised checkpoint. The frozen reference defaults to a copy of that checkpoint and requires additional memory.

The original project predates validation binding. For clean base-model evaluation use a fresh project and repeat preparation before training. Do not retrain a tokenizer in place for a model whose embedding IDs are already fixed. See [validation](validation.md).

## Build a dataset

Set the environment variable `FIT_THAI_CORPUS` on each FIT computer to the parent of `fit_chat_th_v1`. The default is `<projects_root>/datasets/thai_corpus` (derived via `pathlib.Path` so Linux and Windows nodes work without manual edits). No dataset is uploaded when switching nodes. On a new machine copy the starter folder with its source cards and checksums, or use the two scripts below with an empty destination. The preparation script targets a Thai 1,024-token context.

```bash
python -m tools.fetch_thai_chat "$FIT_THAI_CORPUS/fit_chat_th_v1"
python -m tools.prepare_thai_chat "$FIT_THAI_CORPUS/fit_chat_th_v1" "PATH_TO_TOKENIZER_JSON"
```

The pinned sources are [WangchanThaiInstruct](https://huggingface.co/datasets/airesearch/WangchanThaiInstruct), [Wangchan multi-turn](https://huggingface.co/datasets/ThaiSyntheticQA/WangchanThaiInstruct_Multi-turn_Conversation_Dataset), [Han](https://huggingface.co/datasets/pythainlp/han-instruction-dataset) and [OpenAssistant Thai](https://huggingface.co/datasets/pythainlp/oasst2_thai_top1_chat_format). Read the upstream cards and individual row licenses before redistribution. The ready set excludes Wangchan rows marked noncommercial, preserves the official test set separately and mixes human and synthetic content. Automated filters do not verify every answer. Per-row source keys are recorded in the corresponding .sources.jsonl files.

**Import** reads UTF-8 JSONL or Parquet. Choose a training file. Automatic conversion supports messages, ShareGPT, instruction/input/output, user/agent, question/answer, ThaiSum body/summary and chosen/rejected preferences. Mapping controls let you choose custom columns. FIT saves a new artifact, preserving the source. It deduplicates normalized first prompts and long replies before splitting. The validation percentage applies to that artifact. For a single example no validation file is created. Do not combine independently split artifacts without repeating the overlap check.

```json
{"messages":[{"role":"user","content":"ขอตัวอย่างคำทักทายแบบสุภาพ"},{"role":"assistant","content":"สวัสดีครับ ยินดีที่ได้รู้จักครับ"}]}
{"messages":[{"role":"user","content":"สองบวกสองเท่ากับเท่าไร"}],"chosen":"สี่","rejected":"ห้า"}
```

Each line above illustrates a different dataset type. Keep SFT and DPO in separate files. From a terminal use `fit conversations TRAIN_FILE -p PROJECT`, then `fit finetune TRAIN_JSONL -p PROJECT --validation VALIDATION_JSONL --parent CHECKPOINT --max-steps 5 --detach`. Add `--stage dpo` for preference files. Use `fit chat "สวัสดี" -p PROJECT --checkpoint CHECKPOINT` to try a branch.

## Teacher mode

Use a server implementing [Chat Completions](https://platform.openai.com/docs/api-reference/chat/create). Enter a base URL such as `http://127.0.0.1:1234/v1`, the exact model ID, and a token if needed. With a remote FIT node, loopback refers to that node. Use HTTPS or an SSH tunnel. A test sends only a short test prompt. Generation sends the displayed question or document and a Thai instruction through the selected FIT server. Keep sensitive information out of the editor and use a provider whose terms allow training on the results.

Review, edit or reject each draft. Save reviewed examples before leaving the workspace. For DPO, supply an inferior answer as well. A source document is limited to 16,000 displayed characters. The key stays in memory and is omitted from saved datasets. This is example generation for fine-tuning. It does not transfer weights or logits.

## Headless installation

Install the built wheel with `python -m pip install /path/to/forged_in_tokens-0.2.0-py3-none-any.whl` in a dedicated Python 3.11+ environment with the desired PyTorch build. The source option is `uv sync --python 3.12`. Run `fit-server --projects-root /data/fit` on the headless host. On the workstation run `ssh -N -L 8421:127.0.0.1:8420 user@server`. In Studio choose **Local → Add server**, connect to `http://127.0.0.1:8421` with the server token, and test the connection. Only share access with trusted operators who can manage files on the host. Token persistence is optional.

**Job cluster** dispatches independent jobs to selected nodes. Each node needs a local project, checkpoint and data. For SFT and DPO the cluster panel uses the latest project checkpoint and the entered JSONL paths. Use the individual node's SFT Training to choose a specific parent or custom template. See the [server guide](server.md) and [post-training API](posttrain.md).


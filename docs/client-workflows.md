# Find data and plan a training run

## Pick practice material

Open **Dataset Search** in the Prepare menu. Choose Thai or English and select a purpose. Leave the search box empty to browse. FIT sends the words and filters to the public Hugging Face catalog. It does not upload project files or download data during search.

A language tag means a dataset may include that language. Check the dataset card, usage rights and sample rows. Look for private information and duplicated examples. Download a small file before choosing the whole collection.

- Use **Data & Parquet Lab** for articles, books and other text in Parquet.
- Use **SFT Training → Datasets → Import** for questions and answers or conversations in JSONL or Parquet.
- Use the tool example under Datasets to see how to format a function call. Its weather readings are invented.

Open **Program Guide** and select a lesson to see the matching menu button highlighted in amber. Choose **Open** to go there. The server lesson highlights the selector in the top bar.

## How long will it take?

Open **Pre-Flight Prober** with a project loaded. A short speed test gives an estimate for the fastest recommended settings on the tested device. Repeat after changing the model, device, precision or batch. The calculator divides your planned token count by the number processed each second.

You can also enter the chip's peak speed in TFLOPS. FIT estimates tokens per second by multiplying peak operations per second by the usable fraction and dividing by the model's estimated operations per token. The initial 30% is an adjustable guess. Automatic peak values, when known, use FP32. Enter a different peak if your training precision differs. Free memory is checked separately. A run that exceeds available memory may fail before it starts. File transfers, evaluation and saving can take extra time.

## Use a rented GPU or another computer

1. Rent or choose a trusted Linux machine with Python 3.11 or later and the venv module. For GPU training it needs a compatible driver. Verify its SSH host fingerprint against an independent source, save the host key and set up key-based login. FIT uses your local OpenSSH client and respects your SSH configuration.
2. Open **Local → Add server → SSH tunnel**. Enter a name, SSH destination and port. Choose **Install FIT if missing** to allow a user-local installation. You can skip the URL and token fields. Select the new server once setup finishes.
3. The remote project folder is ~/FIT_Projects. No projects or credentials for cloud storage are copied. The automatic setup prefers an existing fit-server command. Otherwise it uses a versioned copy under ~/.local/share/fit and a shared Python environment. Setup may download large dependencies. Check install.log and server.log in that folder on failure.
4. Exiting FIT closes its tunnel. Reconnect using the same name and destination after restarting. Check detached jobs separately. Stop a rental in the provider's own dashboard when done.

**Hybrid Training → Compute budget** can read your Vast.ai balance and list running SSH instances from the first page. Use the hourly rate from a machine or type a quoted rate. **Set up SSH** fills in the server form. Review the destination and user before connecting. FIT does not rent or stop machines. Colab uses the balance and hourly rate you enter. Keep a reserve for interruptions. Use Colab's notebook environment separately from SSH servers.

## Save packed data privately

Choose an existing private destination in **Hybrid Training** and save your settings. Enter only the path in the location field.

| Service | Example path | Local connection | Training host |
| --- | --- | --- | --- |
| Hugging Face | owner/dataset/folder | Private dataset write token | HF_TOKEN |
| Google Cloud Storage | bucket/folder | Google access token or default credentials | Application Default Credentials |
| Supabase | projectref/bucket/folder | Service role JWT for a trusted project | SUPABASE_KEY |

The client holds the key in memory for the check or upload. It never writes it to the cloud plan. Use a trusted local client. Service role keys are powerful, so use a dedicated project. Keep storage credentials off untrusted hosts. Enable bucket-level public access prevention for Google storage. Allow large objects and enough space for two checkpoints. The check can verify that a private destination exists without proving every future write will succeed.

The **Upload packed data** button requires saved settings, a successful storage check and passing local packing and smoke tests. Keep FIT open during upload. Shards encode the original text and must stay private. Repeating an upload skips existing content-addressed shards. Use a different folder for each independent run and a single writer per folder. The command-line prefixes are `hf://`, `gs://` and `sb://`. See [hybrid runs](hybrid.md) for the rest of the workflow.

## Teach function calls

Each training row can include a top-level `tools` list in OpenAI function format. Include the user's question, an assistant turn with `tool_calls`, a `tool` turn with a matching `tool_call_id` for each request, and the assistant's answer. A row can also end on a request. Use unique IDs within each group. Provide JSON object arguments or a string encoding that object. Include examples where no tool is needed.

FIT converts these turns into a fixed text format. The model practices writing the function request and final reply. It sees the descriptions and results as context. The token preview shows what is scored. A complete example must fit in the training length and the tokenizer must preserve the request exactly.

In chat, expand **Test tool calls** and supply the same definitions. Type a simulated result when prompted. For an application, send `tools` and `messages` to `POST /api/posttrain/chat/generate`. The response includes `reply` and `tool_calls`. Send the original conversation plus the assistant call and corresponding tool messages for the next turn. FIT performs basic format and required-field checks. Your application must independently validate the function, argument types, permissions and any real-world actions. FIT never executes a generated request.

import { useEffect } from "react";
import { BookOpen, ChevronRight, Crosshair, ExternalLink } from "lucide-react";
import { GuideIllustration } from "../components/GuideIllustrations";
import { WORKSPACES } from "../components/NavRail";
import { Badge, Button, PageHeader, Panel, PanelSection, SectionHeader } from "../components/ui";
import { useProjectStore } from "../stores/useProjectStore";
import { useUiStore } from "../stores/useUiStore";
import type { WorkspaceId } from "../types/fit";

type GuideTab =
  | "quickstart"
  | "import"
  | "storage"
  | "cleaners"
  | "tokenizer"
  | "training"
  | "chat"
  | "plugins";

function Reference({ tab }: { tab: GuideTab }) {
  const { plugins } = useProjectStore();
  const { setWorkspace } = useUiStore();

  return (
    <div className="space-y-3 mt-3 text-xs text-slate-300 leading-relaxed">
      {tab === "chat" && (
        <div className="space-y-2.5">
          <p>
            Supervised fine-tuning (SFT) masks out prompts, headers, and tool results with{" "}
            <code className="font-mono text-cyan-300">-100</code> so only assistant replies and their
            EOS token contribute to loss. DPO aligns a policy checkpoint against a frozen reference
            using preferred/rejected pairs.
          </p>
          <p>
            Remote nodes can be reached over an SSH tunnel with key authentication and host-key
            verification. Paths, datasets, and storage buckets always refer to the active server.
          </p>
          <Button variant="secondary" size="xs" onClick={() => setWorkspace("conversations")}>
            Open SFT Training
          </Button>
        </div>
      )}

      {tab === "quickstart" && (
        <div className="space-y-2">
          <p>
            Every heavy task (prepare, inspect, probe, train, eval, surgery, export, import HF, QAT,
            prune) spawns a detached OS worker tracked via{" "}
            <code className="font-mono text-cyan-300">status.json</code> and{" "}
            <code className="font-mono text-cyan-300">control.json</code>. Monitor live progress in
            the slim bottom status bar.
          </p>
        </div>
      )}

      {tab === "import" && (
        <div className="space-y-2">
          <p>
            Direct mode reads Parquet footers and streams rows lazily from external drives (0 bytes
            copied into <code className="font-mono text-cyan-300">data/imported/</code>). Auto column
            detection checks <code className="font-mono text-cyan-300">text → content → document → body → sentence</code>.
          </p>
          <p>
            Copy mode duplicates files into{" "}
            <code className="font-mono text-cyan-300">&lt;project&gt;/data/imported/</code> only
            after explicit confirmation showing total GB and free space.
          </p>
        </div>
      )}

      {tab === "storage" && (
        <div className="overflow-x-auto">
          <table className="ide-table">
            <thead>
              <tr>
                <th>Project Path</th>
                <th>Contents</th>
              </tr>
            </thead>
            <tbody>
              {[
                ["fit.yaml", "Single source of truth config (including project.storage paths)."],
                ["fit.db", "SQLite WAL DB: lineage, SHA-256 artifacts, metrics, evals & incidents."],
                ["data/imported/", "Files copied only when Copy mode is chosen."],
                ["artifacts/ *", "Clean JSONL, tokenizer.json, val_*.bin, and packed shards."],
                [".scratch/ *", "Temporary SQLite holdout and MinHash LSH deduplication indexes."],
                ["checkpoints/ *", "Atomic base, SFT, DPO, LoRA/QLoRA, pruned, and QAT checkpoints."],
                ["exports/ *", "Hugging Face safetensors, GGUF conversions, and MODEL_CARD.md."],
              ].map(([p, desc]) => (
                <tr key={p}>
                  <td className="font-mono text-cyan-300 whitespace-nowrap">{p}</td>
                  <td>{desc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === "cleaners" && (
        <div className="space-y-2">
          <p>
            Thai normalization repairs decomposed SARA AM, vowel/tone ordering, double SARA E,
            zero-width junk, and CP874 mojibake. Script-aware MinHash LSH removes near-duplicates on
            disk using bounded RAM.
          </p>
          <p>
            Holdout splitting hashes cleaned text into{" "}
            <code className="font-mono text-cyan-300">split.db</code> before tokenizer training so
            identical documents never leak across train and validation splits.
          </p>
        </div>
      )}

      {tab === "tokenizer" && (
        <div className="space-y-2">
          <p>
            <code className="font-mono text-cyan-300">bilingual_script_isolated</code> splits Thai,
            Latin, and digits before merges so tokens never glue scripts together.{" "}
            <code className="font-mono text-cyan-300">bos_best_fit</code> packs framed documents
            efficiently while masking cross-document attention.
          </p>
        </div>
      )}

      {tab === "training" && (
        <div className="space-y-2">
          <p>
            Explicit BF16/FP32 precision with FP32 norms, RoPE/YaRN, and Z-loss. Hidden 2D weights
            route to NorMuon (or AdamW/Lion) with optional QK-Clip. Spike/NaN Flight Recorder rolls
            back automatically and saves replayable forensic batches.
          </p>
        </div>
      )}

      {tab === "plugins" && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
          {Object.entries(plugins).map(([kind, items]) => (
            <div key={kind} className="rounded-sm bg-fit-canvas p-2.5 space-y-1.5">
              <div className="flex items-center justify-between font-mono text-[11px]">
                <span className="text-cyan-300 uppercase font-semibold">{kind}</span>
                <span className="text-slate-500">{items.length}</span>
              </div>
              <div className="divide-y divide-fit-border/60">
                {items.map((p) => (
                  <div key={p.name} className="py-1.5">
                    <div className="font-mono text-[11px] text-emerald-300">{p.name}</div>
                    <div className="text-[11px] text-slate-400">{p.description}</div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

interface Lesson {
  id: string;
  label: string;
  title: string;
  analogy: string;
  steps: string[];
  workspace: WorkspaceId;
  targetId: string;
  spotlightTitle: string;
  spotlightHint: string;
  sftTab?: string;
  reference?: GuideTab;
}

const LESSONS: Lesson[] = [
  {
    id: "start",
    label: "Start here",
    title: "Create your project home",
    analogy:
      "Think of a project like a labeled binder that keeps your model's settings, reading material, practice notes, and saved copies together in one place.",
    steps: [
      "Click the + New Project button in the top bar.",
      "Pick a folder on a drive that has room for saved models.",
      "Choose your language (Thai, English, or both) and a small starter size.",
    ],
    workspace: "overview",
    targetId: "top-new-project",
    spotlightTitle: "Create a New Project",
    spotlightHint: "Click here to open the project creator and choose your folder, language, and size.",
    reference: "quickstart",
  },
  {
    id: "search",
    label: "Find reading data",
    title: "Search for books & chat examples online",
    analogy:
      "Before a student can learn, they need books to read or sample conversations to practice. Dataset Search helps you browse public libraries safely.",
    steps: [
      "Pick your language and whether you want reading text or chat examples.",
      "Click Search to browse popular, clean collections.",
      "Check the license and avoid mixing test quizzes into practice data.",
    ],
    workspace: "datasets",
    targetId: "dataset-search-submit",
    spotlightTitle: "Run Dataset Search",
    spotlightHint: "Pick your language and type filters on the left, then click here to search.",
  },
  {
    id: "import",
    label: "Bring in text files",
    title: "Point FIT at your text files",
    analogy:
      "Parquet files are like giant digital spreadsheets of stories. By default FIT reads them where they already sit so you do not waste hard drive space copying them.",
    steps: [
      "Keep 'Do not copy files to project directory' selected unless you want duplicates.",
      "Paste or browse to the folder holding your .parquet files.",
      "Click Link Folder to connect them with zero extra bytes copied.",
    ],
    workspace: "data",
    targetId: "data-link-folder",
    spotlightTitle: "Link Your Data Folder",
    spotlightHint: "After picking your folder above, click here to connect your text files.",
    reference: "import",
  },
  {
    id: "clean",
    label: "Wash & keep a quiz",
    title: "Remove messy repeats and hide a fair quiz",
    analogy:
      "If a student peeks at the exam before studying, the score lies. FIT washes messy spelling, removes repeated pages, and locks a small quiz pile aside.",
    steps: [
      "Click Preview 25 Rows to inspect what the cleaning rules keep or fix.",
      "Check that normal stories and names still look clean.",
      "Run preparation so FIT splits Practice and Quiz data fairly.",
    ],
    workspace: "data",
    targetId: "data-preview-clean",
    spotlightTitle: "Preview Cleaning Rules",
    spotlightHint: "Click here to test your cleaning rules on 25 sample rows before building shards.",
    reference: "cleaners",
  },
  {
    id: "tokens",
    label: "Slice into pieces",
    title: "Turn sentences into bite-size pieces",
    analogy:
      "Computers count numbers, not letters. A tokenizer acts like a pair of scissors and a dictionary: it slices words into common pieces and gives each piece an ID number.",
    steps: [
      "Keep the default script-safe settings for Thai + English.",
      "Click Train Tokenizer to build the dictionary from your reading data.",
      "Test a real Thai sentence below to check that pieces turn back into exact text.",
    ],
    workspace: "tokenizer",
    targetId: "tokenizer-train-btn",
    spotlightTitle: "Train the Tokenizer",
    spotlightHint: "Click here to build your tokenizer dictionary in the background.",
    reference: "tokenizer",
  },
  {
    id: "settings",
    label: "Pick model size",
    title: "Choose how big the brain should be",
    analogy:
      "Bigger models remember more facts and write smoother answers, just like a larger notebook holds more notes — but they need more memory and take longer to train.",
    steps: [
      "Pick a preset size from the dropdown (start small like 50M or 125M to test fast).",
      "Open the fit.yaml pane on the right only when you want to inspect raw settings.",
      "Save your settings before running the speed test.",
    ],
    workspace: "config",
    targetId: "config-composer-preset",
    spotlightTitle: "Choose a Model Size Preset",
    spotlightHint: "Pick from 50M up to 7B presets right here — metrics update automatically.",
  },
  {
    id: "time",
    label: "Estimate the wait",
    title: "Check speed and memory before a long run",
    analogy:
      "Before driving across the country, you check how fast the car goes and whether it fits in the garage. The Prober runs a tiny 30-second test on your GPU.",
    steps: [
      "Click Run Probe to time your computer on this model size.",
      "Read the safe memory headroom and estimated total training time.",
      "If memory looks tight, shrink the batch size and test once more.",
    ],
    workspace: "probe",
    targetId: "probe-run-btn",
    spotlightTitle: "Run the Speed & Memory Probe",
    spotlightHint: "Click here to measure real speed and confirm your model fits in GPU memory.",
  },
  {
    id: "training",
    label: "Train the model",
    title: "Practice guessing the next word",
    analogy:
      "Training is like a giant fill-in-the-blank game. Every guess gets graded as 'loss' — smaller numbers mean smarter guesses and cleaner writing.",
    steps: [
      "Set a small Step Cap first (like 25) to confirm everything runs smoothly.",
      "Click Start Training and watch the bottom status bar.",
      "Check that the Quiz score drops along with the Practice score.",
    ],
    workspace: "mission",
    targetId: "mission-start-btn",
    spotlightTitle: "Start Training",
    spotlightHint: "Click here to launch a background training run and watch the live charts.",
    reference: "training",
  },
  {
    id: "chat",
    label: "Teach it to chat",
    title: "Show examples of helpful replies",
    analogy:
      "A brand-new model only knows how to continue sentences. Fine-tuning (SFT) teaches it to take turns by only grading the assistant's answers, not the user's questions.",
    steps: [
      "Open the SFT & DPO tab after loading a conversation dataset.",
      "Pick Full Fine-Tune for small models, or LoRA / QLoRA to save GPU memory.",
      "Compare replies before and after on brand-new questions.",
    ],
    workspace: "conversations",
    targetId: "sft-tune-tab",
    spotlightTitle: "Open SFT & DPO Tuning",
    spotlightHint: "This tab lets you pick Full Fine-Tune, LoRA, or 4-bit QLoRA and launch chat tuning.",
    sftTab: "train",
    reference: "chat",
  },
  {
    id: "tools",
    label: "Teach tool calling",
    title: "Let the model ask your app for help",
    analogy:
      "Instead of guessing today's weather, a tool-trained model writes a polite note asking your app to look it up, waits for the answer, and explains it cleanly.",
    steps: [
      "Click Download Thai example inside the tool-calling row on Datasets.",
      "Import your own tool examples with both the request and the returned result.",
      "Remember: FIT never runs the tool — your own app approves every action.",
    ],
    workspace: "conversations",
    targetId: "sft-tool-sample",
    spotlightTitle: "Download Tool-Calling Example",
    spotlightHint: "Grab the starter JSONL file here to see how tool requests and answers are formatted.",
    sftTab: "data",
  },
  {
    id: "adapt",
    label: "Use ready models",
    title: "Search Hugging Face, upgrade to Looped/MTP & compress",
    analogy:
      "Instead of raising a puppy from scratch, you can search Hugging Face for any ready-made model, inspect its weights automatically, add Looped Transformer depth or Multi-Token Prediction (MTP), trim extra weight (Pruning), or run QAT.",
    steps: [
      "Open Model Tuning from the sidebar and search Hugging Face for any model (like Qwen, OpenThaiGPT, Typhoon, or Llama).",
      "Select a repo to auto-detect safetensors shards, architecture, and VRAM, then import zero-copy.",
      "Use Loop & MTP Upgrade, Model Pruning, or QAT — or jump straight to SFT Training with QLoRA.",
    ],
    workspace: "tuning",
    targetId: "tuning-hf-search",
    spotlightTitle: "Search Hugging Face Models",
    spotlightHint: "Type any model name here to search Hugging Face and auto-detect its available weights.",
  },
  {
    id: "cloud",
    label: "Use cloud GPUs",
    title: "Let a bigger rented computer do the marathon",
    analogy:
      "Prepare and double-check everything on your home PC, pack it into a private locker online, let a fast cloud GPU or TPU train for hours, then bring the finished weights home.",
    steps: [
      "Pick a provider tab (Google Colab, Vast.ai, or RunPod / SSH) to read exact steps.",
      "Verify storage access before approving any upload.",
      "Always shut down your cloud machine when training finishes.",
    ],
    workspace: "hybrid",
    targetId: "hybrid-provider-guides",
    spotlightTitle: "Cloud Provider Guides",
    spotlightHint: "Switch between Colab, Vast.ai, and RunPod/SSH for live rates and setup instructions.",
  },
  {
    id: "server",
    label: "Connect a server",
    title: "Drive another Linux PC from this screen",
    analogy:
      "An SSH tunnel is like a private, locked walkie-talkie wire to a stronger Linux GPU box. You keep clicking right here while that computer does the heavy work.",
    steps: [
      "Click the server selector in the top bar.",
      "Choose Add server and type your SSH login details.",
      "FIT can automatically install itself on the remote server if it is missing.",
    ],
    workspace: "overview",
    targetId: "top-server-selector",
    spotlightTitle: "Switch or Add a Server",
    spotlightHint: "Click here to connect a remote Linux GPU over SSH with optional auto-install.",
  },
  {
    id: "test",
    label: "Test & grade",
    title: "Give every version the same fair quiz",
    analogy:
      "Never trust a gut feeling alone — hand Model A and Model B the exact same unseen questions and check both their score and how natural their replies read.",
    steps: [
      "Pick the checkpoint you want to grade.",
      "Click Run Benchmark on the same held-out test set.",
      "Read sample replies in your target language before keeping a winner.",
    ],
    workspace: "eval",
    targetId: "eval-run-benchmark",
    spotlightTitle: "Run Benchmark Quiz",
    spotlightHint: "Click here to grade your checkpoint fairly against held-out test questions.",
  },
  {
    id: "storage",
    label: "Manage snapshots",
    title: "Keep safe backups and branch experiments",
    analogy:
      "Checkpoints work like video-game save slots. Branching lets you try a bold change (like growing layers or tuning for chat) while keeping your original save untouched.",
    steps: [
      "Find your saved run and step number inside Checkpoints & Surgery.",
      "Use the surgery wizards to scale, resize vocabulary, or branch weights.",
      "Keep at least one clean base copy before experimenting.",
    ],
    workspace: "surgery",
    targetId: "surgery-wizards",
    spotlightTitle: "Checkpoint Surgery Wizards",
    spotlightHint: "Use these safe wizards to branch, scale, or adapt saved checkpoints.",
    reference: "storage",
  },
  {
    id: "export",
    label: "Export & share",
    title: "Pack your model for other apps",
    analogy:
      "Once your model passes its quiz, pack both its brain (weights) and its dictionary (tokenizer) into one neat box that apps like Ollama, LM Studio, or vLLM can open.",
    steps: [
      "Select your best checkpoint.",
      "Click Export Hugging Face (or GGUF) and pick an output folder.",
      "Test a couple of prompts in the Playground before sharing.",
    ],
    workspace: "export",
    targetId: "export-hf-btn",
    spotlightTitle: "Export Your Model",
    spotlightHint: "Click here to bundle your checkpoint and tokenizer for external apps.",
  },
  {
    id: "plugins",
    label: "Extra plugins",
    title: "Swap individual building blocks",
    analogy:
      "FIT is built like Lego bricks. Beginners can stay on the defaults, and power users can swap just one brick — like the cleaner or optimizer — while leaving everything else alone.",
    steps: [
      "Start with the default preset first so you have a baseline score.",
      "Open the fit.yaml pane on the right to see or tweak every option.",
      "Change only one brick at a time so you know what helped.",
    ],
    workspace: "config",
    targetId: "config-yaml-toggle",
    spotlightTitle: "Toggle Raw fit.yaml",
    spotlightHint: "Click here to open the live fit.yaml editor beside the visual form.",
    reference: "plugins",
  },
];

export function Workspace10Guide() {
  const { guideTopic, startGuideSpotlight, setWorkspace } = useUiStore();
  const lesson = LESSONS.find((l) => l.id === guideTopic) ?? LESSONS[0];
  const targetPage = WORKSPACES.find((w) => w.id === lesson.workspace)!;

  useEffect(() => {
    // Do not highlight sidebar menu items; spotlight targets the exact button instead.
    useUiStore.setState({ guideTarget: undefined });
    document.getElementById("guide-lesson")?.closest("main")?.scrollTo(0, 0);
  }, [lesson.id]);

  return (
    <div className="space-y-3 max-w-6xl">
      <PageHeader
        step="docs"
        icon={<BookOpen className="h-4 w-4" />}
        title="Program Guide"
        badge="ELI5"
        badgeTone="info"
        help="Plain-language visual walkthroughs. Click 'Show me the exact button' on any lesson to jump straight to that screen with an amber spotlight around the exact control."
        nextStep={{ label: "Overview", workspace: "overview" }}
      />

      <div className="grid grid-cols-1 md:grid-cols-[210px_minmax(0,1fr)] gap-3 items-start">
        <Panel padded={false} header={<SectionHeader title="Lessons" badge={`${LESSONS.length}`} />}>
          <nav aria-label="Guide lessons" className="divide-y divide-fit-border/60">
            {LESSONS.map((item, idx) => {
              const active = item.id === lesson.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-current={active ? "step" : undefined}
                  onClick={() => useUiStore.setState({ guideTopic: item.id })}
                  className={`w-full px-3 py-2 text-left text-xs flex items-center justify-between gap-2 transition-colors ${
                    active
                      ? "bg-fit-elevated text-cyan-300 font-medium border-l-2 border-cyan-400"
                      : "text-slate-300 hover:bg-fit-elevated/40 hover:text-white border-l-2 border-transparent"
                  }`}
                >
                  <span className="truncate">
                    <span className="font-mono text-[10px] text-slate-500 mr-1.5">
                      {String(idx + 1).padStart(2, "0")}
                    </span>
                    {item.label}
                  </span>
                  {active && <ChevronRight className="h-3.5 w-3.5 shrink-0" />}
                </button>
              );
            })}
          </nav>
        </Panel>

        <Panel
          key={lesson.id}
          id="guide-lesson"
          padded={false}
          header={
            <SectionHeader
              title={lesson.title}
              badge={targetPage.label}
              badgeTone="neutral"
              right={
                <Button
                  variant="primary"
                  size="sm"
                  icon={<Crosshair className="h-3.5 w-3.5" />}
                  onClick={() =>
                    startGuideSpotlight({
                      workspace: lesson.workspace,
                      targetId: lesson.targetId,
                      title: lesson.spotlightTitle,
                      hint: lesson.spotlightHint,
                      sftTab: lesson.sftTab,
                    })
                  }
                >
                  Show me the exact button →
                </Button>
              }
            />
          }
        >
          <PanelSection className="space-y-3">
            <p className="text-sm text-slate-200 leading-relaxed">{lesson.analogy}</p>
            <GuideIllustration topicId={lesson.id} />
          </PanelSection>

          <PanelSection className="space-y-2.5 bg-fit-canvas/30">
            <span className="ide-label block">3 Quick Steps</span>
            <ol className="space-y-2">
              {lesson.steps.map((step, i) => (
                <li key={i} className="flex items-start gap-2.5 text-xs text-slate-200 leading-relaxed">
                  <Badge tone="info" className="shrink-0 mt-0.5">
                    {i + 1}
                  </Badge>
                  <span>{step}</span>
                </li>
              ))}
            </ol>
          </PanelSection>

          <PanelSection className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <Button
                variant="secondary"
                size="sm"
                icon={<ExternalLink className="h-3.5 w-3.5" />}
                onClick={() => {
                  if (lesson.sftTab) {
                    useUiStore.getState().setSftTab(lesson.sftTab);
                  }
                  setWorkspace(lesson.workspace);
                }}
              >
                Open {targetPage.label}
              </Button>
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              Spotlight highlights the exact button in amber on the target screen.
            </span>
          </PanelSection>

          {lesson.reference && (
            <PanelSection>
              <details className="text-xs">
                <summary className="cursor-pointer font-mono text-slate-400 hover:text-cyan-300">
                  Technical reference
                </summary>
                <Reference tab={lesson.reference} />
              </details>
            </PanelSection>
          )}
        </Panel>
      </div>
    </div>
  );
}

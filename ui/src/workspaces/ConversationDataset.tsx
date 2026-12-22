import { useEffect, useState } from "react";
import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  FilePlus2,
  FolderOpen,
  LibraryBig,
  Wrench,
} from "lucide-react";
import { PathBrowserModal } from "../components/PathBrowserModal";
import { Badge, Button, HelpTooltip, Panel, PanelSection, SectionHeader } from "../components/ui";
import { sampleUrl } from "./toolSample";
import {
  studioApi,
  type ConversationFile,
  type Example,
  type Library,
  type Preview,
} from "./conversationApi";

export function FileField({ path, set }: { path: string; set: (v: string) => void }) {
  const [browse, show] = useState(false);
  return (
    <div className="flex gap-1.5 min-w-0">
      <input
        className="ide-input flex-1 font-mono"
        aria-label="Source file"
        value={path}
        placeholder="Parquet or JSONL path"
        onChange={(e) => set(e.target.value)}
      />
      <Button
        variant="secondary"
        size="sm"
        icon={<FolderOpen className="h-3.5 w-3.5" />}
        onClick={() => show(true)}
      >
        Browse…
      </Button>
      <PathBrowserModal
        open={browse}
        mode="file"
        title="Select a data file"
        subtitle="Browse the active FIT computer"
        extensions={["parquet", "jsonl", "ndjson"]}
        initialPath={path}
        onSelect={(v) => {
          set(v);
          show(false);
        }}
        onClose={() => show(false)}
      />
    </div>
  );
}

function Transcript({ example }: { example: Example }) {
  const items = [
    ...example.messages,
    ...(example.chosen
      ? [
          { role: "preferred", content: example.chosen },
          { role: "rejected", content: example.rejected },
        ]
      : []),
  ];
  const roleColor = (role: string) =>
    role === "assistant" || role === "preferred"
      ? "border-emerald-500/60 bg-emerald-500/5"
      : role === "rejected"
        ? "border-rose-500/60 bg-rose-500/5"
        : role === "tool"
          ? "border-amber-500/60 bg-amber-500/5"
          : "border-slate-600/60 bg-fit-canvas";
  return (
    <div className="space-y-2 max-h-[460px] overflow-y-auto fit-scroll" key={items[0]?.content}>
      {items.map(({ role, content }, i) => (
        <div
          key={i}
          className={`border-l-2 rounded-sm px-3 py-2 text-xs space-y-1 ${roleColor(role)}`}
        >
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
            {role}
          </div>
          <p dir="auto" className="text-slate-100 whitespace-pre-wrap leading-relaxed">
            {content}
          </p>
        </div>
      ))}
    </div>
  );
}

const initial = {
  path: "",
  layout: "auto",
  prompt_column: "",
  response_column: "",
  messages_column: "",
  max_rows: 50000,
  validation_percent: 5,
};
const number = (n: number) => n.toLocaleString("en-US");

export function ConversationDataset({
  library,
  current,
  choose,
  saved,
  train,
  teacher,
}: {
  library: Library;
  current?: ConversationFile;
  choose: (v: ConversationFile) => void;
  saved: (v: ConversationFile) => void;
  train: () => void;
  teacher: () => void;
}) {
  const [importing, setImporting] = useState(false);
  const [spec, edit] = useState(initial);
  const [offset, setOffset] = useState(0);
  const [preview, setPreview] = useState<Preview>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const update = (patch: Partial<typeof initial>) => {
    edit((s) => ({ ...s, ...patch }));
    setOffset(0);
    setError("");
  };
  const path = importing ? spec.path.trim() : current?.path;
  const stats = current?.stats;

  useEffect(() => {
    let active = true;
    setPreview(undefined);
    if (!path) return;
    const timer = setTimeout(
      () =>
        studioApi<Preview>("preview", { ...(importing ? spec : {}), path, offset })
          .then((p) => {
            if (active) setPreview(p);
          })
          .catch((e) => {
            if (active) setPreview({ columns: [], problem: e.message });
          }),
      180,
    );
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [path, offset, importing, spec]);

  const prepare = async () => {
    setBusy(true);
    setError("");
    try {
      const dataset = await studioApi<ConversationFile>("import", { ...spec, path });
      setOffset(0);
      saved(dataset);
      setImporting(false);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const column = (key: "prompt_column" | "response_column" | "messages_column", label: string) => (
    <label className="block">
      <span className="ide-label block mb-1">{label}</span>
      <select
        className="ide-input w-full"
        value={spec[key]}
        onChange={(e) => update({ [key]: e.target.value })}
      >
        <option value="">Detect automatically</option>
        {preview?.columns.map((c) => (
          <option key={c} value={c}>
            {c}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
      <Panel
        className="lg:col-span-5"
        padded={false}
        header={
          <SectionHeader
            title={importing ? "Import Conversations" : "Training Dataset"}
            help="Select a prepared dataset or import a JSONL/Parquet file of conversations, Q&A pairs, summaries, tool calls, or DPO preference pairs. Repeated opening prompts are kept out of validation."
            right={
              <Button
                variant="secondary"
                size="xs"
                data-guide-id="sft-import-btn"
                disabled={busy}
                onClick={() => {
                  setImporting(!importing);
                  setOffset(0);
                  setError("");
                }}
                icon={
                  importing ? (
                    <LibraryBig className="h-3.5 w-3.5" />
                  ) : (
                    <FilePlus2 className="h-3.5 w-3.5" />
                  )
                }
              >
                {importing ? "Library" : "Import"}
              </Button>
            }
          />
        }
      >
        <PanelSection className="space-y-3">
          {importing ? (
            <fieldset disabled={busy} className="space-y-3 min-w-0">
              <FileField path={spec.path} set={(v) => update({ ...initial, path: v })} />
              {library.examples.summary && (
                <button
                  type="button"
                  className="text-[11px] font-mono text-cyan-300 hover:text-cyan-200 underline underline-offset-2"
                  onClick={() =>
                    update({
                      ...initial,
                      layout: "summary",
                      path: library.examples.summary!,
                      max_rows: 1000,
                    })
                  }
                >
                  Load ThaiSum sample file
                </button>
              )}
              <label className="block">
                <span className="ide-label block mb-1">Source Format</span>
                <select
                  className="ide-input w-full"
                  value={spec.layout}
                  onChange={(e) =>
                    update({
                      layout: e.target.value,
                      prompt_column: "",
                      response_column: "",
                      messages_column: "",
                    })
                  }
                >
                  <option value="auto">Detect automatically</option>
                  <option value="chat">Messages or ShareGPT</option>
                  <option value="pairs">Question and answer</option>
                  <option value="summary">Article and Thai summary</option>
                  <option value="preference">Preferred and rejected answers</option>
                </select>
              </label>

              {spec.layout === "chat"
                ? column("messages_column", "Conversation column")
                : ["pairs", "summary"].includes(spec.layout) && (
                    <div className="grid grid-cols-2 gap-2">
                      {column("prompt_column", "Input column")}
                      {column("response_column", "Answer column")}
                    </div>
                  )}

              <div className="grid grid-cols-2 gap-2">
                <label className="block">
                  <span className="ide-label block mb-1">Row Limit</span>
                  <input
                    type="number"
                    min={1}
                    max={1000000}
                    className="ide-input w-full tabular-nums"
                    value={spec.max_rows}
                    onChange={(e) => update({ max_rows: Number(e.target.value) })}
                  />
                </label>
                <label className="block">
                  <span className="ide-label block mb-1">Validation %</span>
                  <input
                    type="number"
                    min={1}
                    max={40}
                    className="ide-input w-full tabular-nums"
                    value={spec.validation_percent}
                    onChange={(e) => update({ validation_percent: Number(e.target.value) })}
                  />
                </label>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <button
                  type="button"
                  onClick={teacher}
                  className="text-[11px] font-mono text-slate-400 hover:text-cyan-300"
                >
                  Raw articles without answers? Open Teacher →
                </button>
                <Button
                  variant="primary"
                  loading={busy}
                  disabled={!path || !preview?.example}
                  onClick={prepare}
                >
                  {busy ? "Preparing…" : "Prepare Dataset"}
                </Button>
              </div>
            </fieldset>
          ) : current && stats ? (
            <div className="space-y-3">
              <label className="block">
                <span className="ide-label block mb-1">Active Dataset</span>
                <select
                  className="ide-input w-full"
                  aria-label="Dataset"
                  value={current.path}
                  onChange={(e) => {
                    choose(library.datasets.find((d) => d.path === e.target.value)!);
                    setOffset(0);
                  }}
                >
                  {library.datasets.map((d) => (
                    <option key={d.path} value={d.path}>
                      {d.stats.kind} ·{" "}
                      {d.stats.teacher_model ||
                        d.stats.import?.path.split(/[\\/]/).pop() ||
                        d.name}{" "}
                      · {number(d.stats.train)}
                    </option>
                  ))}
                </select>
              </label>

              <div className="grid grid-cols-3 divide-x divide-fit-border bg-fit-canvas rounded-sm py-2 text-center font-mono tabular-nums">
                <div>
                  <div className="text-[10px] text-slate-500 uppercase">Training</div>
                  <div className="text-sm font-semibold text-white">{number(stats.train)}</div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-500 uppercase">Validation</div>
                  <div className="text-sm font-semibold text-emerald-300">
                    {number(stats.validation)}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-500 uppercase">Multi-turn</div>
                  <div className="text-sm font-semibold text-cyan-300">
                    {number(stats.multi_turn)}
                  </div>
                </div>
              </div>

              {!stats.validation && (
                <p className="text-[11px] text-amber-300">
                  Single-example dataset — add more rows to create a validation split.
                </p>
              )}

              <div className="space-y-1 text-xs">
                <span className="ide-label block">Sources</span>
                {Object.entries(stats.sources).map(([k, v]) => (
                  <div
                    className="flex items-center justify-between py-0.5 border-b border-fit-border/50 last:border-b-0"
                    key={k}
                  >
                    <span className="text-slate-300 truncate">
                      {{
                        multiturn: "Wangchan multi-turn",
                        wangchan: "WangchanThaiInstruct",
                        han: "Han instructions",
                        oasst: "OpenAssistant Thai",
                        reviewed: "Reviewed examples",
                      }[k] || k}
                    </span>
                    <span className="font-mono tabular-nums text-slate-400">{number(v)}</span>
                  </div>
                ))}
              </div>

              <details className="text-[11px] font-mono text-slate-400">
                <summary className="cursor-pointer hover:text-cyan-300">
                  File paths &amp; quality checks
                </summary>
                <div className="mt-2 space-y-1">
                  <div className="truncate text-slate-300" title={current.path}>
                    {current.path}
                  </div>
                  <div className="truncate text-slate-400" title={current.validation_path}>
                    {current.validation_path}
                  </div>
                  {Object.entries(stats.dropped).map(([k, n]) => (
                    <div className="flex justify-between" key={k}>
                      <span>{k}</span>
                      <span>{number(n)}</span>
                    </div>
                  ))}
                  {stats.license_notes && <p className="text-slate-400 pt-1">{stats.license_notes}</p>}
                </div>
              </details>

              <Button
                variant="primary"
                className="w-full"
                onClick={train}
                icon={<ArrowRight className="h-3.5 w-3.5" />}
              >
                Set up {stats.kind}
              </Button>
            </div>
          ) : (
            <div className="space-y-3">
              <p className="text-xs text-slate-300 leading-relaxed">
                Import conversations or Q&amp;A pairs, or draft examples from raw text with a teacher
                model.
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <Button variant="primary" onClick={() => setImporting(true)}>
                  Choose a File
                </Button>
                <Button variant="ghost" onClick={teacher}>
                  Try Teacher
                </Button>
              </div>
            </div>
          )}

          {error && (
            <p className="text-[11px] font-mono text-rose-300" role="alert">
              {error}
            </p>
          )}
        </PanelSection>

        <PanelSection className="bg-fit-canvas/30 space-y-1.5" >
          <div data-guide-id="sft-tool-sample" className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs text-slate-200">
              <Wrench className="h-3.5 w-3.5 text-cyan-400" />
              Tool-calling format
              <HelpTooltip text="Import OpenAI-style JSONL containing tools, messages, assistant tool_calls, and matching tool results. FIT trains the request and final answer only — it never executes generated tool calls." />
            </span>
            <div className="flex items-center gap-2">
              <Badge tone="neutral">JSONL</Badge>
              <a
                className="text-[11px] font-mono text-cyan-300 hover:text-cyan-200 underline underline-offset-2"
                download="thai-tool-calls.jsonl"
                href={sampleUrl}
              >
                Download Thai example
              </a>
            </div>
          </div>
        </PanelSection>
      </Panel>

      <Panel
        className="lg:col-span-7"
        header={
          <SectionHeader
            title="Conversation Preview"
            right={
              path ? (
                <div className="flex items-center gap-1.5 font-mono text-[11px] tabular-nums text-slate-300">
                  <Button
                    variant="secondary"
                    size="xs"
                    aria-label="Previous example"
                    disabled={!offset}
                    onClick={() => setOffset(offset - 1)}
                    icon={<ChevronLeft className="h-3.5 w-3.5" />}
                  />
                  <span>
                    {number(offset + 1)}
                    {!importing && stats && ` / ${number(stats.train)}`}
                  </span>
                  <Button
                    variant="secondary"
                    size="xs"
                    aria-label="Next example"
                    disabled={
                      !preview ||
                      (importing ? offset + 1 >= spec.max_rows : offset + 1 >= (stats?.train || 1))
                    }
                    onClick={() => setOffset(offset + 1)}
                    icon={<ChevronRight className="h-3.5 w-3.5" />}
                  />
                </div>
              ) : null
            }
          />
        }
      >
        {preview?.example ? (
          <Transcript example={preview.example} />
        ) : (
          <p className="text-xs font-mono text-slate-400 py-8 text-center" role="status">
            {preview?.problem ||
              (path
                ? "Reading example…"
                : "Select a file to inspect message roles and answers before training.")}
          </p>
        )}
      </Panel>
    </div>
  );
}

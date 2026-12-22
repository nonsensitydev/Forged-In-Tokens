import { useState } from "react";
import { Check, Plug, Send, Trash2 } from "lucide-react";
import { Button, HelpTooltip, Panel, PanelSection, SectionHeader } from "../components/ui";
import { FileField } from "./ConversationDataset";
import { studioApi, type ConversationFile, type Example, type Preview } from "./conversationApi";

export function Teacher({ source, saved }: { source?: string; saved: (d: ConversationFile) => void }) {
  const [endpoint, setEndpoint] = useState("http://127.0.0.1:1234/v1");
  const [model, setModel] = useState("");
  const [key, setKey] = useState("");
  const [text, setText] = useState("");
  const [path, setPath] = useState("");
  const [column, setColumn] = useState("text");
  const [row, setRow] = useState(1);
  const [mode, setMode] = useState("answer");
  const [checked, setChecked] = useState(false);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [negative, setNegative] = useState("");
  const [preference, setPreference] = useState(false);
  const [queue, setQueue] = useState<Example[]>([]);
  const [status, setStatus] = useState("");
  const [pending, setPending] = useState("");
  const [problem, setProblem] = useState("");

  async function job(label: string, action: () => Promise<void>) {
    setPending(label);
    setProblem("");
    setStatus("");
    try {
      await action();
    } catch (e) {
      setProblem((e as Error).message);
    } finally {
      setPending("");
    }
  }

  const connect = (check: boolean) =>
    job(check ? "Testing connection…" : "Generating draft…", async () => {
      const result = await studioApi<Example>("teacher", {
        endpoint,
        model,
        api_key: key,
        mode: check ? "check" : mode,
        approved: true,
        text: check ? "" : text,
      });
      if (check) {
        setChecked(true);
        setStatus("Model replied to the test prompt.");
        return;
      }
      setQuestion(result.messages[0].content);
      setAnswer(result.messages[1].content);
      setNegative("");
      setStatus("Review and edit the reply before adding it.");
    });

  const load = () =>
    job("Reading example…", async () => {
      const result = await studioApi<Preview>("preview", {
        path,
        text_column: column,
        offset: row - 1,
      });
      if (result.problem || !result.text) {
        throw new Error(result.problem || "Select a text column.");
      }
      setText(result.text);
      setStatus(
        result.truncated
          ? "First 16,000 characters loaded."
          : "Document loaded. Review before sending.",
      );
    });

  const add = () => {
    const messages: Example["messages"] = [{ role: "user", content: question.trim() }];
    if (!preference) messages.push({ role: "assistant", content: answer.trim() });
    setQueue([
      ...queue,
      preference
        ? { messages, chosen: answer.trim(), rejected: negative.trim() }
        : { messages },
    ]);
    setQuestion("");
    setAnswer("");
    setNegative("");
    setText("");
    setProblem("");
    setStatus("Added to review list. Save dataset when ready.");
    if (mode === "document" && path) setRow(row + 1);
  };

  const save = () =>
    job("Saving reviewed examples…", async () => {
      const result = await studioApi<ConversationFile>("save", {
        examples: queue,
        teacher_model: model.trim(),
      });
      setQueue([]);
      setStatus("");
      saved(result);
    });

  const ready = Boolean(endpoint.trim() && model.trim());

  return (
    <fieldset disabled={Boolean(pending)} className="grid grid-cols-1 lg:grid-cols-2 gap-3 items-start">
      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Teacher Model"
            help="Send a question or raw document to any OpenAI-compatible local or cloud model to draft a training answer. API keys remain in memory only."
            right={
              <Button
                variant="secondary"
                size="xs"
                disabled={!ready}
                onClick={() => connect(true)}
                icon={checked ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Plug className="h-3.5 w-3.5" />}
              >
                {checked ? "Connected" : "Test Connection"}
              </Button>
            }
          />
        }
      >
        <PanelSection className="space-y-3">
          <label className="block">
            <span className="ide-label block mb-1">OpenAI-Compatible Base URL</span>
            <input
              className="ide-input w-full font-mono"
              type="url"
              value={endpoint}
              onChange={(e) => {
                setEndpoint(e.target.value);
                setKey("");
                setChecked(false);
              }}
            />
          </label>

          <div className="grid sm:grid-cols-2 gap-2.5">
            <label className="block">
              <span className="ide-label block mb-1">Model ID</span>
              <input
                className="ide-input w-full font-mono"
                value={model}
                disabled={Boolean(queue.length)}
                onChange={(e) => {
                  setModel(e.target.value);
                  setChecked(false);
                }}
                placeholder="Model name from server"
              />
            </label>
            <label className="block">
              <span className="ide-label inline-flex items-center gap-1 mb-1">
                API Key
                <HelpTooltip text="Optional for local servers. Held in memory only and never saved." />
              </span>
              <input
                className="ide-input w-full font-mono"
                type="password"
                autoComplete="off"
                placeholder="Optional (in-memory only)"
                value={key}
                onChange={(e) => {
                  setKey(e.target.value);
                  setChecked(false);
                }}
              />
            </label>
          </div>

          <label className="block">
            <span className="ide-label block mb-1">Draft From</span>
            <select
              className="ide-input w-full"
              value={mode}
              onChange={(e) => {
                setMode(e.target.value);
                setText("");
              }}
            >
              <option value="answer">A question</option>
              <option value="document">A raw document</option>
            </select>
          </label>

          {mode === "document" && (
            <div className="space-y-2.5">
              <FileField path={path} set={setPath} />
              {source && (
                <button
                  type="button"
                  className="text-[11px] font-mono text-cyan-300 hover:text-cyan-200 underline underline-offset-2"
                  onClick={() => {
                    setPath(source);
                    setColumn("text");
                    setRow(1);
                  }}
                >
                  Load FineWeb2 Thai sample file
                </button>
              )}
              <div className="flex items-end gap-2">
                <label className="flex-1 min-w-0">
                  <span className="ide-label block mb-1">Column</span>
                  <input
                    className="ide-input w-full font-mono"
                    value={column}
                    onChange={(e) => setColumn(e.target.value)}
                  />
                </label>
                <label className="w-20">
                  <span className="ide-label block mb-1">Row</span>
                  <input
                    className="ide-input w-full tabular-nums"
                    type="number"
                    min={1}
                    value={row}
                    onChange={(e) => setRow(Number(e.target.value))}
                  />
                </label>
                <Button variant="secondary" size="sm" disabled={!path || !column} onClick={load}>
                  Load Text
                </Button>
              </div>
            </div>
          )}

          <label className="block">
            <span className="ide-label block mb-1">
              {mode === "answer" ? "Question" : "Document Text"}
            </span>
            <textarea
              rows={5}
              maxLength={16000}
              className="ide-textarea w-full"
              placeholder={
                mode === "answer"
                  ? "ทำไมท้องฟ้าถึงเป็นสีฟ้า"
                  : "Paste an article or load a document row above"
              }
              value={text}
              onChange={(e) => setText(e.target.value)}
            />
          </label>

          <Button
            variant="primary"
            className="w-full"
            onClick={() => connect(false)}
            disabled={!ready || !text.trim()}
            icon={<Send className="h-3.5 w-3.5" />}
          >
            {answer ? "Replace Draft" : "Send & Generate"}
          </Button>

          {(pending || status) && (
            <p className="text-[11px] font-mono text-slate-300" role="status">
              {pending || status}
            </p>
          )}
          {problem && (
            <p role="alert" className="text-[11px] font-mono text-rose-300">
              {problem}
            </p>
          )}
        </PanelSection>
      </Panel>

      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Review & Save"
            badge={`${queue.length} / 200`}
            badgeTone={queue.length > 0 ? "info" : "neutral"}
            help="Check facts and tone before adding each example. FIT reserves 5% for validation whenever there are at least two distinct prompts."
            right={
              <select
                aria-label="Training format"
                className="ide-input h-6 text-[11px]"
                disabled={Boolean(queue.length)}
                value={preference ? "DPO" : "SFT"}
                onChange={(e) => setPreference(e.target.value === "DPO")}
              >
                <option value="SFT">SFT</option>
                <option value="DPO">DPO</option>
              </select>
            }
          />
        }
      >
        <PanelSection className="space-y-3">
          <label className="block">
            <span className="ide-label block mb-1">User Message</span>
            <textarea
              rows={3}
              className="ide-textarea w-full"
              value={question}
              placeholder="Teacher draft or your own question"
              onChange={(e) => setQuestion(e.target.value)}
            />
          </label>
          <label className="block">
            <span className="ide-label block mb-1">
              {preference ? "Preferred Answer" : "Assistant Reply"}
            </span>
            <textarea
              rows={5}
              className="ide-textarea w-full"
              value={answer}
              placeholder="Verify facts and tone before adding"
              onChange={(e) => setAnswer(e.target.value)}
            />
          </label>
          {preference && (
            <label className="block">
              <span className="ide-label block mb-1">Rejected Answer</span>
              <textarea
                rows={3}
                className="ide-textarea w-full"
                value={negative}
                onChange={(e) => setNegative(e.target.value)}
              />
            </label>
          )}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Button
              variant="secondary"
              onClick={add}
              disabled={
                !question.trim() ||
                !answer.trim() ||
                queue.length >= 200 ||
                (preference && (!negative.trim() || negative.trim() === answer.trim()))
              }
              icon={<Check className="h-3.5 w-3.5" />}
            >
              Add Reviewed Example
            </Button>
            <Button variant="primary" disabled={!queue.length} onClick={save}>
              Save Dataset
            </Button>
          </div>
        </PanelSection>

        {queue.length > 0 && (
          <PanelSection className="bg-fit-canvas/30 max-h-48 overflow-y-auto fit-scroll space-y-1.5">
            {queue.map((item, i) => (
              <div
                key={i}
                className="flex items-start justify-between gap-2 py-1 border-b border-fit-border/60 last:border-b-0 text-xs"
              >
                <details className="min-w-0 flex-1 break-words">
                  <summary className="cursor-pointer text-slate-200 truncate">
                    {item.messages[0].content}
                  </summary>
                  <p className="text-slate-300 mt-1">{item.chosen || item.messages[1]?.content}</p>
                  {item.rejected && <p className="text-rose-300 mt-1">{item.rejected}</p>}
                </details>
                <Button
                  variant="ghost"
                  size="xs"
                  aria-label="Remove example"
                  onClick={() => setQueue(queue.filter((_, n) => n !== i))}
                  icon={<Trash2 className="h-3.5 w-3.5 text-rose-300" />}
                />
              </div>
            ))}
          </PanelSection>
        )}
      </Panel>
    </fieldset>
  );
}

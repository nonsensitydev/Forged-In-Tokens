import { useState, type FormEvent } from "react";
import { ExternalLink, Lock, Search } from "lucide-react";
import { Badge, Button, PageHeader, Panel, SectionHeader, Toolbar } from "../components/ui";

type Match = { id: string; downloads: number; formats: string[]; license: string; gated: boolean };

export function DatasetSearch() {
  const [results, setResults] = useState<Match[]>();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const params = new URLSearchParams();
    new FormData(event.currentTarget).forEach((v, k) => params.set(k, String(v)));
    setLoading(true);
    setResults(undefined);
    setError("");
    try {
      const response = await fetch("/api/server/local/datasets?" + params);
      if (!response.ok) {
        throw Error("Unable to reach the dataset catalog. Check your connection and retry.");
      }
      setResults((await response.json()).results);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-3">
      <PageHeader
        step="tool"
        title="Dataset Search"
        icon={<Search className="h-4 w-4" />}
        help="Searches the public Hugging Face Hub catalog using only your keywords and filters. Always inspect licenses and sample rows before downloading."
        prevStep={{ label: "Data Lab", workspace: "data" }}
        nextStep={{ label: "SFT Training", workspace: "conversations" }}
      />

      <form onSubmit={search}>
        <Toolbar>
          <fieldset disabled={loading} className="flex flex-wrap items-end gap-2.5 w-full">
            <label className="ide-label flex-1 min-w-[200px]">
              Keyword
              <input
                name="q"
                type="search"
                maxLength={100}
                placeholder="Thai, wiki, instruct, tool…"
                className="ide-input-md w-full mt-1"
              />
            </label>
            <label className="ide-label">
              Language
              <select name="language" className="ide-input-md mt-1">
                <option value="th">Thai</option>
                <option value="en">English</option>
                <option value="all">All</option>
              </select>
            </label>
            <label className="ide-label">
              Purpose
              <select name="kind" className="ide-input-md mt-1">
                <option value="all">Any</option>
                <option value="sft">Chat (SFT)</option>
                <option value="corpus">Pretrain Corpus</option>
                <option value="tools">Tool Calling</option>
              </select>
            </label>
            <Button
              type="submit"
              size="md"
              variant="primary"
              loading={loading}
              data-guide-id="dataset-search-submit"
              icon={<Search className="h-3.5 w-3.5" />}
            >
              Search
            </Button>
          </fieldset>
        </Toolbar>
      </form>

      {error && (
        <div role="alert" className="rounded border border-rose-500/40 bg-rose-950/20 px-3.5 py-2 text-xs font-mono text-rose-200">
          {error}
        </div>
      )}

      <Panel
        padded={false}
        header={
          <SectionHeader
            title="Results"
            badge={results ? `${results.length} MATCHES` : undefined}
            badgeTone={results?.length ? "info" : "neutral"}
            meta="Sorted by downloads · excludes common eval benchmarks"
          />
        }
      >
        {!results && !loading && (
          <div className="px-3.5 py-8 text-center text-xs font-mono text-slate-500">
            Enter a keyword or leave blank to browse popular Thai &amp; English datasets.
          </div>
        )}
        {loading && (
          <div className="px-3.5 py-8 text-center text-xs font-mono text-cyan-300">
            Searching Hugging Face Hub…
          </div>
        )}
        {results && results.length === 0 && (
          <div className="px-3.5 py-8 text-center text-xs font-mono text-slate-400">
            No matches found. Try All languages or a shorter keyword.
          </div>
        )}
        {results && results.length > 0 && (
          <div className="overflow-x-auto">
            <table className="ide-table">
              <thead>
                <tr className="bg-fit-canvas/50">
                  <th className="pl-3.5">Dataset</th>
                  <th>Downloads</th>
                  <th>Formats</th>
                  <th>License</th>
                  <th className="text-right pr-3.5">Links</th>
                </tr>
              </thead>
              <tbody>
                {results.map((r) => {
                  const url = "https://huggingface.co/datasets/" + r.id;
                  return (
                    <tr key={r.id}>
                      <td className="pl-3.5">
                        <div className="flex items-center gap-2 min-w-0">
                          <span className="text-cyan-300 font-medium break-all">{r.id}</span>
                          {r.gated && (
                            <Badge tone="warning" icon={<Lock className="h-2.5 w-2.5" />}>
                              GATED
                            </Badge>
                          )}
                        </div>
                      </td>
                      <td className="text-slate-200 whitespace-nowrap">
                        {r.downloads.toLocaleString()}
                      </td>
                      <td>
                        <div className="flex flex-wrap gap-1">
                          {r.formats.length ? (
                            r.formats.map((f) => (
                              <Badge key={f} tone={f === "parquet" ? "success" : "neutral"}>
                                {f}
                              </Badge>
                            ))
                          ) : (
                            <span className="text-slate-500 text-[11px]">see files</span>
                          )}
                        </div>
                      </td>
                      <td className="text-slate-400 max-w-[160px] truncate" title={r.license}>
                        {r.license}
                      </td>
                      <td className="text-right pr-3.5 whitespace-nowrap">
                        <div className="inline-flex items-center gap-2 text-[11px]">
                          <a
                            href={url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-cyan-300 hover:underline inline-flex items-center gap-1"
                          >
                            Card <ExternalLink className="h-3 w-3" />
                          </a>
                          <a
                            href={url + "/tree/main"}
                            target="_blank"
                            rel="noreferrer"
                            className="text-slate-400 hover:text-slate-200 hover:underline"
                          >
                            Files
                          </a>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}

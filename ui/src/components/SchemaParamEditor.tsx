import { useState } from "react";

interface SchemaParamEditorProps {
  schema?: { properties?: Record<string, any>; required?: string[] };
  values: Record<string, any>;
  onChange: (nextValues: Record<string, any>) => void;
  excludeKeys?: string[];
  columns?: 2 | 3 | 4;
}

interface ResolvedProp {
  type: "string" | "integer" | "number" | "boolean" | "array" | "object";
  nullable: boolean;
  enumValues?: any[];
  itemType?: string;
  defaultVal?: any;
  description?: string;
  minimum?: number;
  maximum?: number;
}

function resolvePropSchema(raw: any): ResolvedProp {
  let nullable = false;
  let core = raw || {};
  if (Array.isArray(raw?.anyOf)) {
    for (const opt of raw.anyOf) {
      if (opt?.type === "null") {
        nullable = true;
      } else {
        core = { ...raw, ...opt };
      }
    }
  }
  const type: ResolvedProp["type"] =
    core.type === "integer" ||
    core.type === "number" ||
    core.type === "boolean" ||
    core.type === "array" ||
    core.type === "object"
      ? core.type
      : "string";
  return {
    type,
    nullable,
    enumValues: Array.isArray(core.enum) ? core.enum : undefined,
    itemType: core.items?.type,
    defaultVal: raw?.default,
    description: raw?.description,
    minimum: core.minimum,
    maximum: core.maximum
  };
}

function JsonParamInput({
  label,
  description,
  value,
  onCommit
}: {
  label: string;
  description?: string;
  value: any;
  onCommit: (parsed: any) => void;
}) {
  const [draft, setDraft] = useState(() => JSON.stringify(value ?? {}, null, 2));
  const [err, setErr] = useState<string | null>(null);

  const handleChange = (txt: string) => {
    setDraft(txt);
    try {
      const parsed = JSON.parse(txt);
      setErr(null);
      onCommit(parsed);
    } catch (e: any) {
      setErr(e?.message || "Invalid JSON");
    }
  };

  return (
    <label className="col-span-full block text-[11px] font-mono text-slate-400" title={description}>
      <div className="flex items-center justify-between mb-1">
        <span>{label} (JSON)</span>
        {err && <span className="text-rose-400">{err}</span>}
      </div>
      <textarea
        value={draft}
        onChange={(e) => handleChange(e.target.value)}
        rows={3}
        className={`w-full rounded border bg-fit-canvas p-1.5 text-[11px] font-mono text-slate-100 focus:outline-none ${
          err ? "border-rose-500/60" : "border-fit-border focus:border-cyan-400"
        }`}
      />
    </label>
  );
}

export function SchemaParamEditor({
  schema,
  values,
  onChange,
  excludeKeys = [],
  columns = 3
}: SchemaParamEditorProps) {
  const props = schema?.properties || {};
  const excluded = new Set(excludeKeys);
  const entries = Object.entries(props).filter(([key]) => !excluded.has(key));

  if (entries.length === 0) {
    return (
      <div className="text-[11px] font-mono text-slate-500">
        No additional configurable parameters for this plugin.
      </div>
    );
  }

  const updateKey = (key: string, nextVal: any) => {
    const next = { ...values };
    if (nextVal === undefined) {
      delete next[key];
    } else {
      next[key] = nextVal;
    }
    onChange(next);
  };

  const gridClass =
    columns === 4
      ? "grid-cols-1 sm:grid-cols-2 lg:grid-cols-4"
      : columns === 2
      ? "grid-cols-1 sm:grid-cols-2"
      : "grid-cols-1 sm:grid-cols-2 lg:grid-cols-3";

  return (
    <div className={`grid ${gridClass} gap-2.5`}>
      {entries.map(([key, rawMeta]) => {
        const meta = resolvePropSchema(rawMeta);
        const cur = key in values ? values[key] : meta.defaultVal;

        if (meta.type === "object" || (meta.type === "array" && !["string", "integer", "number"].includes(meta.itemType || ""))) {
          return (
            <JsonParamInput
              key={key}
              label={key}
              description={meta.description}
              value={cur}
              onCommit={(parsed) => updateKey(key, parsed)}
            />
          );
        }

        if (meta.enumValues) {
          return (
            <label
              key={key}
              title={meta.description}
              className="block text-[11px] font-mono text-slate-400"
            >
              {key}
              <select
                value={cur ?? ""}
                onChange={(e) => updateKey(key, e.target.value)}
                className="mt-0.5 w-full h-7 px-1.5 rounded border border-fit-border bg-fit-canvas text-slate-100"
              >
                {meta.enumValues.map((opt) => (
                  <option key={String(opt)} value={String(opt)}>
                    {String(opt)}
                  </option>
                ))}
              </select>
            </label>
          );
        }

        if (meta.type === "boolean") {
          return (
            <label
              key={key}
              title={meta.description}
              className="flex items-center gap-2 pt-3.5 text-[11px] font-mono text-slate-300 cursor-pointer"
            >
              <input
                type="checkbox"
                checked={Boolean(cur)}
                onChange={(e) => updateKey(key, e.target.checked)}
                className="accent-cyan-400"
              />
              <span>{key}</span>
            </label>
          );
        }

        if (meta.type === "integer" || meta.type === "number") {
          return (
            <label
              key={key}
              title={meta.description}
              className="block text-[11px] font-mono text-slate-400"
            >
              {key}
              <input
                type="number"
                step={meta.type === "integer" ? 1 : "any"}
                min={meta.minimum}
                max={meta.maximum}
                value={cur === null || cur === undefined ? "" : cur}
                placeholder={meta.nullable ? "null" : undefined}
                onChange={(e) => {
                  const rawStr = e.target.value.trim();
                  if (rawStr === "") {
                    updateKey(key, meta.nullable ? null : undefined);
                    return;
                  }
                  const num = meta.type === "integer" ? parseInt(rawStr, 10) : Number(rawStr);
                  if (!Number.isNaN(num)) updateKey(key, num);
                }}
                className="mt-0.5 w-full h-7 px-1.5 rounded border border-fit-border bg-fit-canvas text-slate-100 tabular-nums"
              />
            </label>
          );
        }

        if (meta.type === "array") {
          const textVal = Array.isArray(cur) ? cur.join(", ") : "";
          return (
            <label
              key={key}
              title={meta.description}
              className="col-span-full sm:col-span-2 block text-[11px] font-mono text-slate-400"
            >
              {key} (comma-separated)
              <input
                value={textVal}
                onChange={(e) => {
                  const parts = e.target.value
                    .split(",")
                    .map((s) => s.trim())
                    .filter(Boolean);
                  if (meta.itemType === "integer") {
                    updateKey(
                      key,
                      parts.map((s) => parseInt(s, 10)).filter((n) => !Number.isNaN(n))
                    );
                  } else if (meta.itemType === "number") {
                    updateKey(
                      key,
                      parts.map((s) => Number(s)).filter((n) => !Number.isNaN(n))
                    );
                  } else {
                    updateKey(key, parts);
                  }
                }}
                className="mt-0.5 w-full h-7 px-1.5 rounded border border-fit-border bg-fit-canvas text-slate-100"
              />
            </label>
          );
        }

        return (
          <label
            key={key}
            title={meta.description}
            className="block text-[11px] font-mono text-slate-400"
          >
            {key}
            <input
              value={cur === null || cur === undefined ? "" : String(cur)}
              placeholder={meta.nullable ? "null" : undefined}
              onChange={(e) => {
                const v = e.target.value;
                updateKey(key, v === "" && meta.nullable ? null : v);
              }}
              className="mt-0.5 w-full h-7 px-1.5 rounded border border-fit-border bg-fit-canvas text-slate-100"
            />
          </label>
        );
      })}
    </div>
  );
}

import { useEffect, useRef } from "react";
import * as monaco from "monaco-editor";
import editorWorker from "monaco-editor/esm/vs/editor/editor.worker?worker";

// Configure offline Vite web worker for Monaco without any external CDN calls
if (typeof self !== "undefined" && !(self as any).MonacoEnvironment) {
  (self as any).MonacoEnvironment = {
    getWorker() {
      return new editorWorker();
    }
  };
}

let themeDefined = false;
function ensureFitTheme() {
  if (themeDefined) return;
  themeDefined = true;
  monaco.editor.defineTheme("fit-dark", {
    base: "vs-dark",
    inherit: true,
    rules: [],
    colors: {
      "editor.background": "#0B0E14",
      "editor.lineHighlightBackground": "#131926",
      "editorLineNumber.foreground": "#475569",
      "editorLineNumber.activeForeground": "#22D3EE"
    }
  });
}

interface MonacoYamlEditorProps {
  value: string;
  onChange?: (val: string) => void;
  changedLines?: number[];
  errors?: Array<{ loc: string; msg: string }>;
  readOnly?: boolean;
  height?: number;
}

export function MonacoYamlEditor({
  value,
  onChange,
  changedLines = [],
  errors = [],
  readOnly = false,
  height = 480
}: MonacoYamlEditorProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const editorRef = useRef<monaco.editor.IStandaloneCodeEditor | null>(null);
  const decoRef = useRef<string[]>([]);
  const suppressRef = useRef(false);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    ensureFitTheme();
    const editor = monaco.editor.create(el, {
      value,
      language: "yaml",
      theme: "fit-dark",
      readOnly,
      minimap: { enabled: false },
      fontSize: 12,
      fontFamily: "JetBrains Mono, ui-monospace, monospace",
      lineNumbers: "on",
      scrollBeyondLastLine: false,
      automaticLayout: true,
      tabSize: 2
    });
    editorRef.current = editor;

    const sub = editor.onDidChangeModelContent(() => {
      if (suppressRef.current) return;
      onChange?.(editor.getValue());
    });

    return () => {
      sub.dispose();
      editor.dispose();
      editorRef.current = null;
    };
  }, [readOnly]);

  useEffect(() => {
    const editor = editorRef.current;
    if (!editor) return;
    if (editor.getValue() !== value) {
      suppressRef.current = true;
      editor.setValue(value);
      suppressRef.current = false;
    }
  }, [value]);

  useEffect(() => {
    const editor = editorRef.current;
    if (!editor) return;
    const decos: monaco.editor.IModelDeltaDecoration[] = changedLines.map((ln) => ({
      range: new monaco.Range(ln, 1, ln, 1),
      options: {
        isWholeLine: true,
        className: "monaco-changed-line",
        linesDecorationsClassName: "monaco-changed-glyph"
      }
    }));
    decoRef.current = editor.deltaDecorations(decoRef.current, decos);
  }, [changedLines]);

  useEffect(() => {
    const editor = editorRef.current;
    const model = editor?.getModel();
    if (!model) return;
    const markers: monaco.editor.IMarkerData[] = errors.map((e, idx) => ({
      severity: monaco.MarkerSeverity.Error,
      message: `${e.loc}: ${e.msg}`,
      startLineNumber: Math.min(model.getLineCount(), idx + 1),
      startColumn: 1,
      endLineNumber: Math.min(model.getLineCount(), idx + 1),
      endColumn: 80
    }));
    monaco.editor.setModelMarkers(model, "fit-pydantic", markers);
  }, [errors]);

  return (
    <div
      ref={hostRef}
      style={{ height: `${height}px` }}
      className="w-full rounded border border-fit-border overflow-hidden"
    />
  );
}

interface MonacoYamlDiffProps {
  original: string;
  modified: string;
  height?: number;
}

export function MonacoYamlDiffViewer({ original, modified, height = 360 }: MonacoYamlDiffProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const diffRef = useRef<monaco.editor.IStandaloneDiffEditor | null>(null);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    ensureFitTheme();
    const diffEditor = monaco.editor.createDiffEditor(el, {
      theme: "fit-dark",
      readOnly: true,
      automaticLayout: true,
      minimap: { enabled: false },
      fontSize: 12,
      fontFamily: "JetBrains Mono, ui-monospace, monospace",
      renderSideBySide: true
    });
    const origModel = monaco.editor.createModel(original, "yaml");
    const modModel = monaco.editor.createModel(modified, "yaml");
    diffEditor.setModel({ original: origModel, modified: modModel });
    diffRef.current = diffEditor;

    return () => {
      diffEditor.dispose();
      origModel.dispose();
      modModel.dispose();
      diffRef.current = null;
    };
  }, [original, modified]);

  return (
    <div
      ref={hostRef}
      style={{ height: `${height}px` }}
      className="w-full rounded border border-fit-border overflow-hidden"
    />
  );
}

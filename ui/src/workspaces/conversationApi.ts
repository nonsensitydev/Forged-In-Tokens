export type Example = {
  messages: Array<{ role: "system" | "user" | "assistant"; content: string }>;
  chosen?: string;
  rejected?: string;
};

export type ConversationFile = {
  path: string;
  validation_path: string;
  name?: string;
  stats: {
    kind: "SFT" | "DPO";
    train: number;
    validation: number;
    multi_turn: number;
    dropped: Record<string, number>;
    sources: Record<string, number>;
    teacher_model?: string;
    import?: { path: string };
    license_notes?: string;
  };
};

export type Library = { datasets: ConversationFile[]; examples: { summary?: string; text?: string } };
export type Preview = { example?: Example; problem?: string; text?: string; columns: string[]; truncated?: boolean };

export async function studioApi<T>(action: string, body?: unknown): Promise<T> {
  const response = await fetch("/api/conversations/" + action, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  const result = await response.json();
  if (!response.ok) {
    const message = Array.isArray(result.detail)
      ? result.detail.map((e: {msg: string}) => e.msg).join(". ")
      : result.detail;
    throw new Error(message || "The selected FIT server could not complete the request.");
  }
  return result;
}

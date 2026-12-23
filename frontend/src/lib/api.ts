export type QueryResponse = {
  request_id: string;
  status: "ok" | "blocked" | "error";
  route: "RAG" | "DIRECT" | null;
  block_score: number | null;
  blocked: boolean;
  answer: string | null;
  contexts: { chunk_id: number; content: string; score: number }[];
  jev_decision_ms: number | null;
  total_request_ms: number;
  error: string | null;
};

export type EvaluationResponse = {
  faithfulness: number | null;
  answer_relevancy: number | null;
  context_precision: number | null;
};

export type QueryStep = {
  step: string;
  status: "running" | "done" | "failed";
  elapsed_ms: number;
};

export async function sendEvaluation(input: {
  query: string; answer: string; contexts: string[];
}): Promise<EvaluationResponse> {
  try {
    const response = await fetch("/api/evaluate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    });
    if (response.status !== 200) throw new Error();
    const body: unknown = await response.json();
    if (!body || typeof body !== "object") throw new Error();
    const row = body as Record<string, unknown>;
    const metrics = ["faithfulness", "answer_relevancy", "context_precision"];
    if (Object.keys(row).length !== 3 || !metrics.every(name => nullableNumber(row[name])))
      throw new Error();
    return row as EvaluationResponse;
  } catch {
    throw new Error("Evaluation unavailable.");
  }
}

export function validPrompt(text: string) {
  return text.trim().length > 0 && text.length <= 10000;
}

const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);
const nullableNumber = (value: unknown) => value === null || finite(value);
const nullableString = (value: unknown) => value === null || typeof value === "string";

function isQueryResponse(value: unknown): value is QueryResponse {
  if (!value || typeof value !== "object") return false;
  const row = value as Record<string, unknown>;
  return typeof row.request_id === "string" &&
    ["ok", "blocked", "error"].includes(String(row.status)) &&
    (row.route === null || row.route === "RAG" || row.route === "DIRECT") &&
    nullableNumber(row.block_score) && typeof row.blocked === "boolean" &&
    nullableString(row.answer) && nullableString(row.error) &&
    nullableNumber(row.jev_decision_ms) && finite(row.total_request_ms) &&
    Array.isArray(row.contexts) && row.contexts.every(chunk =>
      chunk && Number.isInteger(chunk.chunk_id) && typeof chunk.content === "string" && finite(chunk.score)) &&
    (row.status !== "ok" || (row.route !== null && typeof row.answer === "string" && !row.blocked)) &&
    (row.status !== "blocked" || row.blocked) &&
    ((row.status === "ok" && row.route === "RAG") || row.contexts.length === 0);
}

async function readQueryStream(body: ReadableStream<Uint8Array>, signal: AbortSignal,
                               onStep: (step: QueryStep) => void,
                               onDelta?: (text: string) => void): Promise<QueryResponse> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      signal.throwIfAborted();
      if (done) throw new Error("Incomplete query stream");
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop() ?? "";
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event && isQueryResponse(event.result)) return event.result;
        if (event && typeof event.delta === "string") {
          onDelta?.(event.delta);
          continue;
        }
        if (!event || typeof event.step !== "string" ||
            !["running", "done", "failed"].includes(event.status) ||
            !finite(event.elapsed_ms) || event.elapsed_ms < 0) {
          throw new Error("Invalid progress event");
        }
        onStep(event);
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}

export async function sendQuery(query: string, signal: AbortSignal,
                                onStep?: (step: QueryStep) => void,
                                onDelta?: (text: string) => void): Promise<QueryResponse> {
  if (!validPrompt(query)) throw new Error("Enter a question of at most 10,000 characters.");
  let response: Response;
  try {
    signal.throwIfAborted();
    response = await fetch(onStep ? "/api/query/stream" : "/api/query", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }), signal,
    });
  } catch (error) {
    if (signal.aborted) signal.throwIfAborted();
    if (error instanceof Error && error.name === "AbortError") throw error;
    throw new Error("Could not reach the server. Please try again.");
  }
  signal.throwIfAborted();
  if (response.status === 422) throw new Error("Enter a question of at most 10,000 characters.");
  if (response.status === 502 || response.status === 504)
    throw new Error("Backend service unavailable. Please try again.");
  let body: unknown;
  try {
    if (onStep && response.ok && response.body &&
        response.headers.get("content-type")?.startsWith("application/x-ndjson")) {
      return await readQueryStream(response.body, signal, onStep, onDelta);
    }
    body = await response.json();
  } catch {
    signal.throwIfAborted();
    throw new Error("The server returned an invalid response. Please try again.");
  }
  signal.throwIfAborted();
  const expectedStatus = response.status === 200 ? "ok" : response.status === 403 ? "blocked" :
    [500, 503].includes(response.status) ? "error" : null;
  if (!isQueryResponse(body) || body.status !== expectedStatus)
    throw new Error("The server returned an invalid response. Please try again.");
  return body;
}

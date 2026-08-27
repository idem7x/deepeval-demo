/**
 * System-under-test access.
 *
 * The Python suites call `apps.backend.chat.service.answer()` in-process;
 * from TS the same code path is reached through `POST /chat` — the route is
 * a thin wrapper over that very function, so metric scores still reflect
 * production behaviour. Multi-turn history threads through `session_id`
 * (the backend keeps the running transcript server-side).
 *
 * `generateDirect` covers the two Python tests that bypass the chat service
 * and hit the adapter directly (JSON mode, arena contestants).
 */

import { OpenAIModel } from "deepeval/models";
import { BACKEND_URL, SUT_MODEL } from "./config.js";

export interface AnswerOptions {
  useRag?: boolean;
  ragK?: number;
  ragFilters?: Record<string, string>;
  systemPrompt?: string;
  temperature?: number;
  maxTokens?: number;
  sessionId?: string;
}

export interface AnswerResult {
  text: string;
  /** Raw chunk texts — what DeepEval expects as retrievalContext. */
  retrievalContext: string[];
  sessionId: string;
}

export async function answer(question: string, opts: AnswerOptions = {}): Promise<AnswerResult> {
  const res = await fetch(`${BACKEND_URL}/chat`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      provider: "openai",
      model: SUT_MODEL,
      message: question,
      session_id: opts.sessionId ?? null,
      use_rag: opts.useRag ?? true,
      rag_k: opts.ragK ?? 5,
      rag_filters: opts.ragFilters ?? {},
      system_prompt: opts.systemPrompt ?? null,
      temperature: opts.temperature ?? 0.0,
      max_tokens: opts.maxTokens ?? 600,
      stream: false,
    }),
  });
  if (!res.ok) {
    throw new Error(`POST /chat -> ${res.status}: ${await res.text()}`);
  }
  const body = (await res.json()) as {
    session_id: string;
    text: string;
    retrieved_context: Array<{ text: string }>;
  };
  return {
    text: body.text,
    retrievalContext: body.retrieved_context.map((c) => c.text),
    sessionId: body.session_id,
  };
}

/** Drop the server-side session so dialog fixtures don't leak state. */
export async function clearSession(sessionId: string): Promise<void> {
  await fetch(`${BACKEND_URL}/chat/sessions/${sessionId}`, { method: "DELETE" }).catch(() => {});
}

/** One-shot generation straight at the provider, no chat service / RAG.
 * Counterpart of the tests that call `chat_adapter.chat()` directly. */
export async function generateDirect(system: string, prompt: string, maxTokens = 200): Promise<string> {
  const model = new OpenAIModel({ model: SUT_MODEL, temperature: 0, max_tokens: maxTokens });
  const result = await model.generate(`${system}\n\n${prompt}`);
  return result.output;
}

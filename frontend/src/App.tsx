import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  ChevronRight,
  Copy,
  Moon,
  Sun,
  Plus,
  Search,
  Square,
} from "lucide-react";
import { BotAvatar } from "bot-avatars";
import { Button } from "@/components/ui/button";
import { Source, SourceContent, SourceTrigger } from "@/components/ui/source";
import {
  Sidebar,
  SidebarContent,
  SidebarGroup,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarProvider,
  SidebarTrigger,
  useSidebar,
} from "@/components/ui/sidebar";
import {
  MessageScrollerProvider,
  MessageScroller,
  MessageScrollerViewport,
  MessageScrollerContent,
  MessageScrollerItem,
  MessageScrollerButton,
} from "@/components/ui/message-scroller";
import {
  MessageResponse,
  MessageAction,
} from "@/components/ai-elements/message";
import {
  PromptInput,
  PromptInputAction,
  PromptInputActions,
  PromptInputTextarea,
} from "@/components/prompt-kit/prompt-input";
import { sendEvaluation, sendQuery, validPrompt, type EvaluationResponse, type QueryResponse, type QueryStep } from "@/lib/api";
type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  text: string;
  stopped?: boolean;
  result?: QueryResponse;
  error?: boolean;
  query?: string;
  evaluation?: "running" | EvaluationResponse;
  steps?: QueryStep[];
};
type Thread = { id: string; title: string; messages: ChatMessage[] };
const initialThreads: Thread[] = [{ id: "welcome", title: "New conversation", messages: [] }];
type PendingRequest = { threadId: string; messageId: string; controller: AbortController };

function RunningStepTime() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const started = performance.now();
    const timer = setInterval(() => setSeconds(Math.floor((performance.now() - started) / 1000)), 1000);
    return () => clearInterval(timer);
  }, []);
  return <span aria-hidden="true">{formatDuration(seconds * 1000)}</span>;
}

function formatDuration(ms: number) {
  if (ms < 1) return "<1 ms";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

function PipelineTimings({ steps, pending, result }: {
  steps: QueryStep[];
  pending: boolean;
  result?: QueryResponse;
}) {
  const running = steps.find(step => step.status === "running");
  const last = steps.at(-1);
  const label = pending ? running?.step ?? "Finishing request…"
    : last?.status === "failed" ? `${last.step} failed`
      : last?.status === "running" ? `${last.step} interrupted` : "Response timing";
  return (
    <details className="pipeline-timings">
      <summary>
        <ChevronRight className="pipeline-chevron" aria-hidden="true" />
        <span role={pending ? "status" : undefined}>{label}</span>
        {pending && running ? <RunningStepTime key={running.step} />
          : result ? <span>{formatDuration(result.total_request_ms)} total</span> : null}
      </summary>
      <dl className="pipeline-breakdown" aria-label="Pipeline timings">
        {steps.map(step => (
          <div key={step.step}>
            <dt>{step.step}</dt>
            <dd>{step.status === "running" ? pending ? "Running" : "Interrupted"
              : `${step.status === "failed" ? "Failed · " : ""}${formatDuration(step.elapsed_ms)}`}</dd>
          </div>
        ))}
      </dl>
    </details>
  );
}

function errorHeading(code?: string | null): string {
  if (!code) return "Request failed";
  if (code.startsWith("gateway-")) return "Gateway unavailable";
  const labels: Record<string, string> = {
    "database-error": "Database unavailable",
    "retrieval-error": "Retrieval failed",
    "generation-error": "Generation failed",
  };
  return labels[code] ?? "Request failed";
}
function ChatApp() {
  const { setOpenMobile } = useSidebar();
  const [dark, setDark] = useState(() =>
    document.documentElement.classList.contains("dark")
  );
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    document.documentElement.style.colorScheme = dark ? "dark" : "light";
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", dark ? "#181818" : "#ffffff");
  }, [dark]);
  function toggleTheme() {
    const next = !dark;
    setDark(next);
    try {
      localStorage.setItem("rag-theme", next ? "dark" : "light");
    } catch {
      /* Theme still works when storage is unavailable. */
    }
  }
  const [threads, setThreads] = useState<Thread[]>(initialThreads);
  const [activeId, setActiveId] = useState("welcome");
  const [input, setInput] = useState("");
  const [toast, setToast] = useState("");
  const [search, setSearch] = useState("");
  const [searching, setSearching] = useState(false);
  const [pending, setPending] = useState<PendingRequest | null>(null);
  const requestRef = useRef<PendingRequest | null>(null);
  const evaluationRef = useRef(new Set<string>());
  const composerRef = useRef<HTMLDivElement>(null);
  const active = threads.find(thread => thread.id === activeId)!;

  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(""), 3500);
    return () => clearTimeout(timer);
  }, [toast]);
  useEffect(() => () => {
    requestRef.current?.controller.abort();
    requestRef.current = null;
  }, []);

  function stop() {
    const request = requestRef.current;
    if (!request) return;
    requestRef.current = null;
    request.controller.abort();
    setPending(null);
    setThreads(prev => prev.map(thread => thread.id === request.threadId ? {
      ...thread,
      messages: thread.messages.map(message => message.id === request.messageId
        ? { ...message, stopped: true } : message),
    } : thread));
  }
  function switchThread(id: string) {
    stop();
    setActiveId(id);
    setInput("");
    setOpenMobile(false);
  }
  function newChat() {
    stop();
    const id = crypto.randomUUID();
    setThreads(prev => [
      { id, title: "New conversation", messages: [] },
      ...prev,
    ]);
    setActiveId(id);
    setInput("");
    setOpenMobile(false);
    requestAnimationFrame(() =>
      composerRef.current?.querySelector("textarea")?.focus()
    );
  }
  async function submit() {
    if (!validPrompt(input) || requestRef.current) return;
    const text = input;
    const messageId = crypto.randomUUID();
    const request = { threadId: activeId, messageId, controller: new AbortController() };
    requestRef.current = request;
    setPending(request);
    setThreads(prev => prev.map(thread => thread.id === request.threadId ? {
      ...thread,
      title: thread.messages.length ? thread.title : text.trim().slice(0, 38),
      messages: [...thread.messages,
        { id: crypto.randomUUID(), role: "user", text },
        { id: messageId, role: "assistant", text: "", query: text }],
    } : thread));
    setInput("");
    try {
      const result = await sendQuery(text, request.controller.signal, step => {
        if (requestRef.current !== request) return;
        setThreads(prev => prev.map(thread => thread.id === request.threadId ? {
          ...thread,
          messages: thread.messages.map(message => {
            if (message.id !== messageId) return message;
            const steps = message.steps ?? [];
            return { ...message, steps: steps.some(item => item.step === step.step)
              ? steps.map(item => item.step === step.step ? step : item) : [...steps, step] };
          }),
        } : thread));
      }, delta => {
        if (requestRef.current !== request) return;
        setThreads(prev => prev.map(thread => thread.id === request.threadId ? {
          ...thread,
          messages: thread.messages.map(message => message.id === messageId
            ? { ...message, text: message.text + delta } : message),
        } : thread));
      });
      if (requestRef.current !== request || request.controller.signal.aborted) return;
      setThreads(prev => prev.map(thread => thread.id === request.threadId ? {
        ...thread,
        messages: thread.messages.map(message => message.id === request.messageId
          ? { ...message, text: result.answer?.replace(/^\s*assistant\s*:\s*/i, "") ?? "No answer returned.", result } : message),
      } : thread));
    } catch (error) {
      if (requestRef.current !== request || request.controller.signal.aborted) return;
      setThreads(prev => prev.map(thread => thread.id === request.threadId ? {
        ...thread,
        messages: thread.messages.map(message => message.id === request.messageId
          ? { ...message, text: error instanceof Error ? error.message : "The request failed. Please try again.", error: true }
          : message),
      } : thread));
    } finally {
      // An old response must never clear a newer request's loading state.
      if (requestRef.current === request) {
        requestRef.current = null;
        setPending(null);
      }
    }
  }
  async function evaluateAnswer(threadId: string, messageId: string) {
    const message = threads.find(thread => thread.id === threadId)?.messages.find(row => row.id === messageId);
    const result = message?.result;
    if (!message?.query || message.stopped || message.error || result?.status !== "ok" ||
      result.route !== "RAG" || result.blocked || !result.answer?.trim() ||
      message.evaluation || evaluationRef.current.has(messageId)) return;
    // Claim before awaiting or rendering, so two clicks cannot start two requests.
    evaluationRef.current.add(messageId);
    const update = (evaluation: "running" | EvaluationResponse) => setThreads(prev => prev.map(thread => thread.id === threadId ? {
      ...thread,
      messages: thread.messages.map(row => row.id === messageId ? { ...row, evaluation } : row),
    } : thread));
    update("running");
    try {
      update(await sendEvaluation({
        query: message.query, answer: result.answer,
        contexts: result.contexts.map(chunk => chunk.content),
      }));
    } catch {
      update({ faithfulness: null, answer_relevancy: null, context_precision: null });
    }
  }
  async function copy(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setToast("Answer copied");
    } catch {
      setToast("Clipboard unavailable. Select the answer text to copy.");
    }
  }
  const composer = (
    <div className="composer-wrap" ref={composerRef}>
      <PromptInput
        key={activeId}
        value={input}
        onValueChange={setInput}
        isLoading={!!pending}
        onSubmit={submit}
        className="w-full max-w-(--breakpoint-md)"
      >
        <PromptInputTextarea
          className="dark:bg-transparent"
          placeholder="Ask me anything..."
          aria-label="Ask your knowledge"
          disabled={!!pending}
        />
        <PromptInputActions className="justify-end pt-2">
          <PromptInputAction
            tooltip={pending ? "Cancel waiting" : "Send message"}
          >
            <Button
              type="button"
              variant="default"
              size="icon"
              className="h-8 w-8 rounded-full"
              disabled={!pending && !validPrompt(input)}
              aria-label={pending ? "Cancel waiting" : "Send message"}
              onClick={pending ? stop : submit}
            >
              {pending ? (
                <Square className="size-5 fill-current" />
              ) : (
                <ArrowUp className="size-5" />
              )}
            </Button>
          </PromptInputAction>
        </PromptInputActions>
      </PromptInput>
    </div>
  );

  const recentThreads = threads.filter(thread => thread.messages.length > 0);
  return (
    <>
      <Sidebar>
        <SidebarHeader className="flex flex-row items-center justify-between gap-2 px-2 py-4">
          <div className="flex items-center gap-2 px-2">
            <span className="brand-wordmark">RAG</span>
          </div>
          <Button
            variant="ghost"
            size="icon"
            className="size-8"
            aria-label="Search conversations"
            onClick={() => setSearching(v => !v)}
          >
            <Search className="size-4" />
          </Button>
        </SidebarHeader>
        <SidebarContent className="pt-4">
          <div className="px-4">
            <Button variant="outline" className="mb-4 w-full" onClick={newChat}>
              <Plus className="size-4" />
              New Chat
            </Button>
            {searching && (
              <input
                className="conversation-search"
                aria-label="Find a conversation"
                placeholder="Search chats..."
                autoFocus
                value={search}
                onChange={e => setSearch(e.target.value)}
              />
            )}
          </div>
          {["Today", "Yesterday"].map((period, group) => (
            <SidebarGroup key={period}>
              <SidebarGroupLabel>{period}</SidebarGroupLabel>
              <SidebarMenu>
                {recentThreads
                  .filter(
                    (t, i) =>
                      (group === 0 ? i < 2 : i >= 2) &&
                      t.title.toLowerCase().includes(search.toLowerCase())
                  )
                  .map(t => (
                    <SidebarMenuButton
                      key={t.id}
                      isActive={t.id === activeId}
                      onClick={() => switchThread(t.id)}
                    >
                      <span>{t.title}</span>
                    </SidebarMenuButton>
                  ))}
              </SidebarMenu>
            </SidebarGroup>
          ))}
          {search &&
            !recentThreads.some(t =>
              t.title.toLowerCase().includes(search.toLowerCase())
            ) && (
              <p className="px-4 text-sm text-muted-foreground">
                No conversations found.
              </p>
            )}
        </SidebarContent>
      </Sidebar>
      <SidebarInset>
        <main className="chat-main">
          <header className="chat-header">
            <SidebarTrigger className="-ml-1" />
            <span className="min-w-0 flex-1 truncate">{active.title}</span>
            <Button
              variant="ghost"
              size="icon"
              className="theme-toggle size-8 rounded-full"
              onClick={toggleTheme}
              aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
              title={dark ? "Switch to light mode" : "Switch to dark mode"}
              aria-pressed={dark}
            >
              {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </Button>
          </header>
          <div className="transcript">
            <MessageScrollerProvider
              key={activeId}
              autoScroll={!!pending}
              defaultScrollPosition="start"
            >
              <MessageScroller className="h-full">
                <MessageScrollerViewport>
                  <MessageScrollerContent
                    className="transcript-content"
                    aria-busy={!!pending}
                  >
                    {active.messages.length === 0 && (
                      <div className="empty-chat">
                        <BotAvatar
                          type="clover"
                          size={64}
                          theme={dark ? "dark" : "light"}
                          interactive={false}
                          jumpEvery={0}
                          shading="fabric"
                        />
                        <h1>How can I help?</h1>
                      </div>
                    )}
                    {active.messages.map((message, index) => (
                      <MessageScrollerItem
                        key={message.id}
                        messageId={message.id}
                        className="message-row"
                      >
                        {message.role === "user" ? (
                          <div className="user-message">
                            <p>{message.text}</p>
                          </div>
                        ) : (
                          <div className="assistant-message group">
                            <div className="bot-avatar">
                              <BotAvatar
                                type="clover"
                                paused={pending?.messageId !== message.id}
                                size={32}
                                theme={dark ? "dark" : "light"}
                                interactive={false}
                                jumpEvery={0}
                                shading="fabric"
                              />
                            </div>
                            <div className="assistant-body">
                              {(message.error || message.result?.status === "error") && <p role="alert">{errorHeading(message.result?.error)}</p>}
                              {message.result?.status === "blocked" && <p role="status">Request refused</p>}
                              {!!message.steps?.length && (
                                <PipelineTimings steps={message.steps} result={message.result}
                                  pending={pending?.messageId === message.id} />
                              )}
                              {message.text ? (
                                <MessageResponse
                                  isAnimating={pending?.messageId === message.id && !message.result}
                                >
                                  {message.text}
                                </MessageResponse>
                              ) : message.stopped ? (
                                <p>Waiting cancelled.</p>
                              ) : pending?.messageId === message.id && !message.steps?.length ? <p role="status">Starting request…</p> : null}
                              {message.result && (
                                <p className="text-xs text-muted-foreground mt-2">
                                  Route: {message.result.route ?? "unavailable"}
                                  {!message.steps?.length && ` · Total: ${formatDuration(message.result.total_request_ms)}`}
                                </p>
                              )}
                              {message.result?.status === "ok" && message.result.route === "RAG" &&
                                message.result.contexts.length > 0 && (
                                  <div
                                    className="citations"
                                    aria-label="Answer sources"
                                  >
                                    <span>Sources</span>
                                    {message.result.contexts.map((chunk, i) => (
                                      <Source key={chunk.chunk_id}>
                                        <SourceTrigger
                                          label={i + 1}
                                          title={`Chunk ${chunk.chunk_id}`}
                                        />
                                        <SourceContent
                                          title={`Chunk ${chunk.chunk_id}`}
                                          description={chunk.content}
                                        />
                                      </Source>
                                    ))}
                                  </div>
                                )}
                              {message.stopped && (
                                <p className="stopped-label">
                                  Browser waiting cancelled; server processing may continue.
                                </p>
                              )}
                              {message.result?.status === "ok" && message.result.route === "RAG" &&
                                !message.result.blocked && !!message.result.answer?.trim() &&
                                !message.stopped && !message.error && message.query && (
                                  <div className="mt-2" aria-live="polite">
                                    {!message.evaluation || message.evaluation === "running" ? (
                                      <Button
                                        variant="outline"
                                        size="sm"
                                        disabled={message.evaluation === "running"}
                                        onClick={() => evaluateAnswer(active.id, message.id)}
                                      >
                                        {message.evaluation === "running" ? "Evaluating..." : "Evaluate Answer"}
                                      </Button>
                                    ) : (
                                      <dl className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
                                        <div><dt>Faithfulness</dt><dd>{message.evaluation.faithfulness?.toFixed(3) ?? "N/A"}</dd></div>
                                        <div><dt>Answer relevancy</dt><dd>{message.evaluation.answer_relevancy?.toFixed(3) ?? "N/A"}</dd></div>
                                        <div><dt>Context precision</dt><dd>{message.evaluation.context_precision?.toFixed(3) ?? "N/A"}</dd></div>
                                      </dl>
                                    )}
                                  </div>
                                )}
                              {message.result?.status === "ok" && <div
                                className={`message-actions ${index === active.messages.length - 1 ? "last-actions" : ""}`}
                              >
                                <MessageAction
                                  tooltip="Copy"
                                  label="Copy answer"
                                  onClick={() => copy(message.text)}
                                >
                                  <Copy className="size-4" />
                                </MessageAction>
                              </div>}
                            </div>
                          </div>
                        )}
                      </MessageScrollerItem>
                    ))}
                  </MessageScrollerContent>
                </MessageScrollerViewport>
                <MessageScrollerButton
                  aria-label="Scroll to latest message"
                  className="scroll-latest"
                />
              </MessageScroller>
            </MessageScrollerProvider>
          </div>
          <div className="composer-dock">{composer}</div>
        </main>
      </SidebarInset>
      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </>
  );
}
export default function App() {
  return (
    <SidebarProvider>
      <ChatApp />
    </SidebarProvider>
  );
}

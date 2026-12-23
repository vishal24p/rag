import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import vm from "node:vm";
import ts from "typescript";

// Exercise the real handlers without adding a production state abstraction.
const source = readFileSync(new URL("../App.tsx", import.meta.url), "utf8");
const tree = ts.createSourceFile("App.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const handlers: string[] = [];
function collect(node: ts.Node) {
  if (ts.isFunctionDeclaration(node) && ["submit", "stop", "evaluateAnswer", "errorHeading"].includes(node.name?.text ?? ""))
    handlers.push(node.getText(tree));
  ts.forEachChild(node, collect);
}
collect(tree);
assert.equal(handlers.length, 4);
const code = ts.transpileModule(handlers.join("\n"), {
  compilerOptions: { target: ts.ScriptTarget.ES2022 },
}).outputText;

test("ignores stale chat requests after Stop", async () => {
  for (const [oldOutcome, answer, expected] of [
    ["resolve", "new answer", "new answer"],
    ["reject", "assistant : new answer", "new answer"],
    ["resolve", " \nAsSiStAnT\t:  new answer", "new answer"],
    ["reject", "Text mentions assistant: internally.", "Text mentions assistant: internally."],
  ]) {
    const requests: { resolve: (value: unknown) => void; reject: (error: Error) => void }[] = [];
    let threads = [
      { id: "first", title: "first", messages: [] as { text: string; stopped?: boolean }[] },
      { id: "second", title: "second", messages: [] as { text: string; stopped?: boolean }[] },
    ];
    let pending: unknown;
    const context = {
      requestRef: { current: null }, activeId: "first", input: "old query",
      crypto: { randomUUID }, AbortController,
      validPrompt: () => true,
      sendQuery: () => new Promise((resolve, reject) => requests.push({ resolve, reject })),
      setInput: () => {},
      setPending: (value: unknown) => { pending = value; },
      setThreads: (update: (rows: typeof threads) => typeof threads) => { threads = update(threads); },
    };
    const runtime = vm.createContext(context);
    vm.runInContext(code, runtime);
    const oldRun = vm.runInContext("submit()", runtime);
    vm.runInContext("stop()", runtime);
    assert.equal(pending, null);
    context.activeId = "second";
    context.input = "new query";
    const newRun = vm.runInContext("submit()", runtime);
    const newPending = pending;
    if (oldOutcome === "resolve") requests[0].resolve({ answer: "stale answer" });
    else requests[0].reject(new Error("stale failure"));
    await oldRun;
    assert.equal(pending, newPending, "old finally must not clear the new request");
    assert.equal(threads[0].messages[1].text, "");
    assert.equal(threads[0].messages[1].stopped, true);
    requests[1].resolve({ answer, status: "ok" });
    await newRun;
    assert.equal(threads[1].messages[1].text, expected);
    assert.equal(pending, null);
  }
});

test("handles evaluation eligibility, failures and duplicate requests", async () => {
  for (const failed of [false, true]) {
    const answer = {
      id: "answer", role: "assistant", text: "Displayed answer", query: "original question",
      result: { status: "ok", route: "RAG", blocked: false, answer: "Original answer", contexts: [{ content: "source" }] },
    };
    let threads = [{ id: "first", title: "first", messages: [answer] }];
    let resolve!: (scores: unknown) => void;
    let reject!: (error: Error) => void;
    const calls: unknown[] = [];
    const runtime = vm.createContext({
      threads, evaluationRef: { current: new Set() },
      sendEvaluation: (input: unknown) => {
        calls.push(input);
        return new Promise((done, fail) => { resolve = done; reject = fail; });
      },
      setThreads: (update: (rows: typeof threads) => typeof threads) => { threads = update(threads); },
    });
    vm.runInContext(code, runtime);
    const run = vm.runInContext('evaluateAnswer("first", "answer")', runtime);
    assert.equal((threads[0].messages[0] as unknown as { evaluation: string }).evaluation, "running");
    await vm.runInContext('evaluateAnswer("first", "answer")', runtime);
    assert.equal(calls.length, 1, "duplicate click must not evaluate twice");
    assert.equal(JSON.stringify(calls[0]), JSON.stringify({ query: "original question", answer: "Original answer", contexts: ["source"] }));
    // Completion targets the original message even after the active conversation changes.
    vm.runInContext('activeId = "second"', runtime);
    if (failed) reject(new Error("private failure"));
    else resolve({ faithfulness: 0.8, answer_relevancy: 0.9, context_precision: 0.7 });
    await run;
    const message = threads[0].messages[0] as typeof answer & { evaluation: unknown };
    assert.equal(message.text, "Displayed answer");
    assert.equal(JSON.stringify(message.evaluation), JSON.stringify(failed
      ? { faithfulness: null, answer_relevancy: null, context_precision: null }
      : { faithfulness: 0.8, answer_relevancy: 0.9, context_precision: 0.7 }));
    await vm.runInContext('evaluateAnswer("first", "answer")', runtime);
    assert.equal(calls.length, 1, "completed or failed evaluation must not retry");
  }

  for (const change of [
    { result: undefined }, { stopped: true }, { error: true },
    { result: { status: "ok", route: "DIRECT", answer: "answer" } },
    { result: { status: "blocked", route: "RAG", answer: "answer" } },
    { result: { status: "error", route: "RAG", answer: "answer" } },
    { result: { status: "ok", route: "RAG", blocked: true, answer: "answer" } },
    { result: { status: "ok", route: "RAG", answer: "" } },
  ]) {
    const runtime = vm.createContext({
      threads: [{ id: "first", messages: [{ id: "answer", query: "q", ...change }] }],
      evaluationRef: { current: new Set() },
      sendEvaluation: () => assert.fail("ineligible answer evaluated"),
      setThreads: () => assert.fail("ineligible answer changed"),
    });
    vm.runInContext(code, runtime);
    await vm.runInContext('evaluateAnswer("first", "answer")', runtime);
  }
});

test("renders evaluation eligibility, loading and scores", () => {
  // Render the actual evaluation JSX with a tiny element factory; no DOM dependency.
  let evaluationView = "";
  function findEvaluationView(node: ts.Node) {
    if (ts.isJsxExpression(node) && node.expression &&
      node.expression.getText(tree).startsWith('message.result?.status === "ok"') &&
      node.expression.getText(tree).includes("Evaluate Answer"))
      evaluationView = node.expression.getText(tree);
    ts.forEachChild(node, findEvaluationView);
  }
  findEvaluationView(tree);
  assert.ok(evaluationView);
  const viewCode = ts.transpileModule(`output = (${evaluationView})`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.React, jsxFactory: "element" },
    fileName: "view.tsx",
  }).outputText;
  const successful = { query: "q", result: { status: "ok", route: "RAG", answer: "answer" } };
  type Element = { type: string; props: Record<string, unknown>; children: unknown[] };
  function renderEvaluation(message: unknown) {
    const runtime = vm.createContext({
      message, Button: "button", output: undefined,
      element: (type: string, props: Record<string, unknown> | null, ...children: unknown[]) => ({ type, props, children }),
    });
    vm.runInContext(viewCode, runtime);
    return runtime.output as Element | undefined;
  }
  assert.equal((renderEvaluation(successful)?.children[0] as Element).children[0], "Evaluate Answer");
  assert.equal((renderEvaluation({ ...successful, evaluation: "running" })?.children[0] as Element).props.disabled, true);
  for (const result of [undefined, { status: "ok", route: "DIRECT" },
    { status: "blocked", route: "RAG" }, { status: "error", route: "RAG" }]) {
    assert.ok(!renderEvaluation({ ...successful, result }), "ineligible answer must have no evaluation UI");
  }
  const completedView = renderEvaluation({ ...successful, evaluation: {
    faithfulness: 0.8, answer_relevancy: null, context_precision: 0.7,
  } })?.children[0] as Element;
  assert.equal(completedView.type, "dl");
  assert.equal(completedView.children.length, 3);
  assert.equal(JSON.stringify(completedView).includes('"button"'), false);
});

test("maps backend errors to chat headings", () => {
  const headingRuntime = vm.createContext({});
  vm.runInContext(code, headingRuntime);
  for (const [codeValue, expectedHeading] of [
    ["database-error", "Database unavailable"],
    ["gateway-timeout", "Gateway unavailable"],
    ["gateway-unavailable", "Gateway unavailable"],
    ["retrieval-error", "Retrieval failed"],
    ["generation-error", "Generation failed"],
    ["unknown-error", "Request failed"],
    ["", "Request failed"],
    [null, "Request failed"],
    [undefined, "Request failed"],
  ] as const) {
    assert.equal(
      (headingRuntime as { errorHeading: (code?: string | null) => string }).errorHeading(codeValue),
      expectedHeading,
    );
  }
});

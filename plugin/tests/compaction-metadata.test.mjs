import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { __test } from "../index.js";

function writeSessionFile(name, entries) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "scoped-memory-test-"));
  const file = path.join(dir, name);
  fs.writeFileSync(file, `${entries.map((entry) => JSON.stringify(entry)).join("\n")}\n`, "utf8");
  return { dir, file };
}

function cleanup(dir) {
  fs.rmSync(dir, { recursive: true, force: true });
}

function nextTurn() {
  return new Promise((resolve) => setImmediate(resolve));
}

function testNormalizeSkipsNonMessageEntries() {
  const entries = [
    { type: "model_change", id: "m1" },
    { type: "thinking_level_change", id: "t1" },
    { type: "custom", id: "c1" },
    { type: "message", id: "msg-user" },
    { type: "message", id: "msg-assistant" }
  ];

  assert.equal(__test.normalizeFirstKeptEntryId(entries, "m1"), "msg-user");
  assert.equal(__test.normalizeFirstKeptEntryId(entries, "t1"), "msg-user");
  assert.equal(__test.normalizeFirstKeptEntryId(entries, "msg-assistant"), "msg-assistant");
}

function testRepairRewritesInvalidFirstKeptEntryId() {
  const entries = [
    { type: "session", version: 3, id: "session-root" },
    { type: "model_change", id: "m1", parentId: null },
    { type: "custom", id: "c1", parentId: "m1" },
    { type: "message", id: "msg-user", parentId: "c1", message: { role: "user", content: [{ type: "text", text: "hello" }] } },
    { type: "message", id: "msg-assistant", parentId: "msg-user", message: { role: "assistant", content: [{ type: "text", text: "hi" }] } },
    { type: "compaction", id: "cmp-1", parentId: "msg-assistant", firstKeptEntryId: "m1", summary: "bad" }
  ];

  const { dir, file } = writeSessionFile("repair.jsonl", entries);
  try {
    const repaired = __test.repairLastCompactionEntry(file, entries, {
      firstKeptEntryId: "m1",
      summary: "fixed"
    });

    assert.ok(repaired);
    assert.equal(repaired.firstKeptEntryId, "msg-user");
    assert.equal(repaired.summary, "fixed");

    const parsed = __test.readTranscriptEntries(file);
    const last = parsed.at(-1);
    assert.equal(last.type, "compaction");
    assert.equal(last.firstKeptEntryId, "msg-user");
    assert.equal(last.summary, "fixed");
  } finally {
    cleanup(dir);
  }
}

function testFallbackCompactionUsesMessageFirstKeptEntryId() {
  const entries = [
    { type: "model_change", id: "m1", parentId: null },
    { type: "custom", id: "c1", parentId: "m1" },
    { type: "message", id: "msg-user", parentId: "c1", message: { role: "user", content: [{ type: "text", text: "keep me" }] } },
    { type: "message", id: "msg-assistant", parentId: "msg-user", message: { role: "assistant", content: [{ type: "text", text: "noted" }] } }
  ];

  const { dir, file } = writeSessionFile("fallback.jsonl", entries);
  try {
    const appended = __test.appendFallbackCompactionEntry(file, entries, "summary");

    assert.ok(appended);
    assert.equal(appended.parentId, "msg-assistant");
    assert.equal(appended.firstKeptEntryId, "msg-assistant");

    const parsed = __test.readTranscriptEntries(file);
    const last = parsed.at(-1);
    assert.equal(last.type, "compaction");
    assert.equal(last.firstKeptEntryId, "msg-assistant");
  } finally {
    cleanup(dir);
  }
}

function testTrimRecentMessagesKeepsRequiredToolCall() {
  const messages = [
    { role: "user", content: [{ type: "text", text: "Find the last processed URL." }] },
    { role: "assistant", content: [{ type: "toolCall", id: "call-1", name: "memory_search", arguments: { query: "last processed url" } }] },
    { role: "toolResult", toolCallId: "call-1", toolName: "memory_search", content: [{ type: "text", text: "result" }] },
    { role: "assistant", content: [{ type: "text", text: "The last processed URL was ..." }] }
  ];

  const trimmed = __test.trimRecentMessages(messages, 2);

  assert.equal(trimmed.length, 3);
  assert.equal(trimmed[0].role, "assistant");
  assert.equal(trimmed[0].content[0].type, "toolCall");
  assert.equal(trimmed[1].role, "toolResult");
}

function testTrimRecentMessagesKeepsWholeMultiResultToolBatch() {
  const messages = [
    { role: "user", content: [{ type: "text", text: "Read startup files." }] },
    {
      role: "assistant",
      content: [
        { type: "toolCall", id: "call-a", name: "read", arguments: { path: "SOUL.md" } },
        { type: "toolCall", id: "call-b", name: "read", arguments: { path: "USER.md" } }
      ]
    },
    { role: "toolResult", toolCallId: "call-a", toolName: "read", content: [{ type: "text", text: "soul" }] },
    { role: "toolResult", toolCallId: "call-b", toolName: "read", content: [{ type: "text", text: "user" }] },
    { role: "assistant", content: [{ type: "text", text: "Loaded." }] }
  ];

  const trimmed = __test.trimRecentMessages(messages, 2);

  assert.equal(trimmed.length, 4);
  assert.equal(trimmed[0].role, "assistant");
  assert.equal(trimmed[1].toolCallId, "call-a");
  assert.equal(trimmed[2].toolCallId, "call-b");
}

async function testAfterTurnQueueSerializesWorkPerScope() {
  const starts = [];
  const resolvers = [];
  const runPython = async (_api, args) => {
    starts.push(args.join(" "));
    await new Promise((resolve) => {
      resolvers.push(resolve);
    });
    return "ok";
  };
  const queue = __test.createAfterTurnQueue({ config: { plugins: { entries: { "scoped-memory": { config: {} } } } } }, { runPython, logger: { warn() {} } });

  const first = queue("scope-1", ["first.py"], "{}");
  const second = queue("scope-1", ["second.py"], "{}");

  await nextTurn();
  assert.equal(starts.length, 1);
  assert.equal(starts[0], "first.py");

  resolvers.shift()();
  await first;
  await nextTurn();
  assert.equal(starts.length, 2);
  assert.equal(starts[1], "second.py");

  resolvers.shift()();
  await second;
}

await (async function run() {
  testNormalizeSkipsNonMessageEntries();
  testRepairRewritesInvalidFirstKeptEntryId();
  testFallbackCompactionUsesMessageFirstKeptEntryId();
  testTrimRecentMessagesKeepsRequiredToolCall();
  testTrimRecentMessagesKeepsWholeMultiResultToolBatch();
  await testAfterTurnQueueSerializesWorkPerScope();
})();

console.log("plugin regression tests passed");

import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DEFAULT_MEMORY_ROOT = path.resolve(__dirname, "..");

function getPluginConfig(api) {
  return api.config?.plugins?.entries?.["scoped-memory"]?.config ?? {};
}

function getMemoryRoot(api) {
  const cfg = getPluginConfig(api);
  return typeof cfg.memoryRoot === "string" && cfg.memoryRoot.trim() ? cfg.memoryRoot.trim() : DEFAULT_MEMORY_ROOT;
}

function getPythonBin(api) {
  const cfg = getPluginConfig(api);
  return typeof cfg.pythonBin === "string" && cfg.pythonBin.trim() ? cfg.pythonBin.trim() : "python3";
}

function getTopK(api) {
  const cfg = getPluginConfig(api);
  return Number.isInteger(cfg.topK) && cfg.topK > 0 ? cfg.topK : 8;
}

function getIncludeMemories(api) {
  const cfg = getPluginConfig(api);
  return cfg.includeMemories !== false;
}

function getMaxContextChars(api) {
  const cfg = getPluginConfig(api);
  return Number.isInteger(cfg.maxContextChars) && cfg.maxContextChars > 0 ? cfg.maxContextChars : 12000;
}

function getRecentMessageWindow(api) {
  const cfg = getPluginConfig(api);
  return Number.isInteger(cfg.recentMessageWindow) && cfg.recentMessageWindow > 0 ? cfg.recentMessageWindow : 20;
}

function getPruneEveryTurns(api) {
  const cfg = getPluginConfig(api);
  return Number.isInteger(cfg.pruneEveryTurns) && cfg.pruneEveryTurns > 0 ? cfg.pruneEveryTurns : 50;
}

function getAssembleTimeoutMs(api) {
  const cfg = getPluginConfig(api);
  return Number.isInteger(cfg.assembleTimeoutMs) && cfg.assembleTimeoutMs > 0 ? cfg.assembleTimeoutMs : 15000;
}

function getAfterTurnTimeoutMs(api) {
  const cfg = getPluginConfig(api);
  return Number.isInteger(cfg.afterTurnTimeoutMs) && cfg.afterTurnTimeoutMs > 0 ? cfg.afterTurnTimeoutMs : 180000;
}

function scopeFor(params) {
  return String(params.sessionKey || params.sessionId || "").trim();
}

function stringifyContent(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts = [];
    for (const item of content) {
      if (!item || typeof item !== "object") continue;
      if (item.type === "text" && typeof item.text === "string") parts.push(item.text);
      else if (item.type === "thinking" && typeof item.thinking === "string") parts.push(`[thinking]\n${item.thinking}`);
      else if (item.type === "toolCall") parts.push(`[tool_call:${item.name || "tool"}] ${JSON.stringify(item.arguments || {})}`);
      else if (item.type === "toolResult") parts.push(`[tool_result] ${JSON.stringify(item)}`);
    }
    return parts.join("\n\n");
  }
  if (content == null) return "";
  try {
    return JSON.stringify(content);
  } catch {
    return String(content);
  }
}

function extractLatestUserQuery(messages) {
  if (!Array.isArray(messages)) return "";
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const msg = messages[i];
    if (msg?.role === "user") {
      const text = stringifyContent(msg.content).trim();
      if (text) return text;
    }
  }
  return "";
}

function getToolCallIds(message) {
  const content = message?.content;
  if (!Array.isArray(content)) return [];
  return content
    .filter((item) => item && typeof item === "object" && item.type === "toolCall" && item.id)
    .map((item) => String(item.id));
}

function trimRecentMessages(messages, recentWindow) {
  if (!Array.isArray(messages) || messages.length <= recentWindow) return messages;

  let start = Math.max(0, messages.length - recentWindow);
  const missingToolCallIds = new Set();

  for (let i = start; i < messages.length; i += 1) {
    const message = messages[i];
    if (message?.role === "toolResult" && message.toolCallId) {
      missingToolCallIds.add(String(message.toolCallId));
    }
    for (const toolCallId of getToolCallIds(message)) {
      missingToolCallIds.delete(toolCallId);
    }
  }

  while (start > 0 && missingToolCallIds.size > 0) {
    start -= 1;
    const message = messages[start];
    if (message?.role === "toolResult" && message.toolCallId) {
      missingToolCallIds.add(String(message.toolCallId));
    }
    for (const toolCallId of getToolCallIds(message)) {
      missingToolCallIds.delete(toolCallId);
    }
  }

  return messages.slice(start);
}

function formatError(error) {
  return error instanceof Error ? error.message : String(error);
}

function runPython(api, args, opts = {}) {
  const memoryRoot = getMemoryRoot(api);
  const pythonBin = getPythonBin(api);
  return new Promise((resolve, reject) => {
    const child = spawn(pythonBin, args, {
      cwd: memoryRoot,
      env: process.env,
      stdio: ["pipe", "pipe", "pipe"]
    });

    let stdout = "";
    let stderr = "";
    let settled = false;
    const timeoutMs = opts.timeoutMs ?? 30000;
    const timeout = setTimeout(() => {
      if (settled) return;
      settled = true;
      child.kill("SIGKILL");
      reject(new Error(`python command timed out after ${timeoutMs}ms`));
    }, timeoutMs);

    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });
    child.on("error", (error) => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      reject(error);
    });
    child.on("close", (code, signal) => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      if (code === 0) {
        resolve(stdout);
        return;
      }
      const detail = stderr.trim() || stdout.trim() || `signal=${signal ?? "none"}`;
      reject(new Error(`python exited with code ${code ?? "null"}: ${detail}`));
    });

    if (opts.stdin) child.stdin.end(opts.stdin);
    else child.stdin.end();
  });
}

function createAfterTurnQueue(api, deps = {}) {
  const runPythonImpl = deps.runPython ?? runPython;
  const logger = deps.logger ?? console;
  const queues = new Map();

  return function enqueue(scope, args, payload) {
    const previous = queues.get(scope) ?? Promise.resolve();
    const work = previous
      .catch(() => {})
      .then(async () => {
        try {
          await runPythonImpl(api, args, {
            stdin: payload,
            timeoutMs: getAfterTurnTimeoutMs(api)
          });
        } catch (error) {
          logger.warn("[scoped-memory] afterTurn worker failed:", formatError(error));
        }
      });

    const tracked = work.finally(() => {
      if (queues.get(scope) === tracked) queues.delete(scope);
    });
    queues.set(scope, tracked);
    return tracked;
  };
}

function resolveOpenClawDistDir() {
  const argv1 = typeof process.argv[1] === "string" ? process.argv[1] : "";
  if (!argv1) throw new Error("cannot resolve OpenClaw dist dir from process.argv[1]");
  return path.dirname(argv1);
}

function resolveCompactRuntimeModulePath() {
  const distDir = resolveOpenClawDistDir();
  const entries = fs.readdirSync(distDir, { withFileTypes: true });
  const match = entries
    .filter((entry) => entry.isFile() && /^compact\.runtime-.*\.js$/.test(entry.name))
    .map((entry) => entry.name)
    .sort()[0];
  if (!match) throw new Error(`no compact runtime module found in ${distDir}`);
  return path.join(distDir, match);
}

async function importCompactRuntime() {
  const modulePath = resolveCompactRuntimeModulePath();
  return import(pathToFileURL(modulePath).href);
}

function normalizeCurrentTokenCount(runtimeContext, currentTokenCount) {
  if (typeof currentTokenCount === "number" && Number.isFinite(currentTokenCount) && currentTokenCount > 0) {
    return Math.floor(currentTokenCount);
  }
  const fallback = runtimeContext?.currentTokenCount;
  if (typeof fallback === "number" && Number.isFinite(fallback) && fallback > 0) {
    return Math.floor(fallback);
  }
  return undefined;
}

function readTranscriptEntries(sessionFile) {
  if (!sessionFile || !fs.existsSync(sessionFile)) return [];
  const raw = fs.readFileSync(sessionFile, "utf8");
  return raw
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      try {
        return JSON.parse(line);
      } catch {
        return null;
      }
    })
    .filter(Boolean);
}

function findEntryIndexById(entries, id) {
  if (!Array.isArray(entries) || !id) return -1;
  return entries.findIndex((entry) => String(entry?.id || "").trim() === String(id).trim());
}

function findNextMessageEntryId(entries, startIndex = 0) {
  if (!Array.isArray(entries)) return "";
  for (let i = Math.max(0, startIndex); i < entries.length; i += 1) {
    const entry = entries[i];
    if (entry?.type === "message" && entry?.id) return String(entry.id).trim();
  }
  return "";
}

function normalizeFirstKeptEntryId(entries, preferredId) {
  if (!Array.isArray(entries) || entries.length === 0) return "";
  const preferredIndex = findEntryIndexById(entries, preferredId);
  if (preferredIndex >= 0) {
    const preferredEntry = entries[preferredIndex];
    if (preferredEntry?.type === "message" && preferredEntry?.id) {
      return String(preferredEntry.id).trim();
    }
    const nextMessageId = findNextMessageEntryId(entries, preferredIndex + 1);
    if (nextMessageId) return nextMessageId;
  }
  return findNextMessageEntryId(entries, 0);
}

function extractEntryMessageText(entry) {
  const message = entry?.message;
  if (!message) return "";
  return stringifyContent(message.content).trim();
}

function extractTextBlocks(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((block) => block && typeof block === "object" && block.type === "text" && typeof block.text === "string")
    .map((block) => block.text)
    .join("\n")
    .trim();
}

function sanitizeConversationText(text) {
  if (typeof text !== "string") return "";
  return text
    .replace(/\[\[(?:reply_to_current|reply_to_message)\]\]\s*/gu, "")
    .replace(/^Sender \(untrusted metadata\):\s*```(?:json)?\s*[\s\S]*?```\s*/iu, "")
    .replace(/^```(?:json)?\s*[\s\S]*?```\s*/iu, "")
    .replace(/^System:\s*\[[^\]]+\]\s*Compacted[^\n]*\s*/iu, "")
    .replace(/^\[[^\]]+\]\s*/u, "")
    .replace(/^json\s*/iu, "")
    .replace(/\s+/gu, " ")
    .trim();
}

function collectConversationFacts(entries) {
  const facts = [];
  for (const entry of entries) {
    if (entry?.type !== "message") continue;
    const role = String(entry.message?.role || "").trim().toLowerCase();
    if (role !== "user" && role !== "assistant") continue;
    const content = entry.message?.content;
    const text = sanitizeConversationText(extractTextBlocks(content));
    if (/^⚙️\s*Compaction failed:/iu.test(text) || /^Compaction failed:/iu.test(text)) continue;
    if (!text) continue;
    facts.push({ role, text });
  }
  return facts;
}

function extractExactIdentifiers(text) {
  const matches = text.match(/\b[a-zA-Z0-9_:\/.~-]*\d[a-zA-Z0-9_:\/.~-]*\b/g) ?? [];
  return [...new Set(matches)]
    .filter((token) => !/^\d{4}-\d{2}-\d{2}$/.test(token))
    .filter((token) => !/^\d{1,2}:\d{2}$/.test(token))
    .filter((token) => !/^gmt[+-]?\d+$/i.test(token))
    .slice(0, 12);
}

function summaryLooksEmpty(summary) {
  if (typeof summary !== "string") return true;
  const normalized = summary.toLowerCase();
  return normalized.includes("conversation was empty")
    || normalized.includes("no conversation content was provided")
    || normalized.includes("no messages were present inside <conversation>")
    || normalized.includes("no conversation context to summarize")
    || normalized.includes("the provided conversation contained no messages");
}

function summaryNeedsRewrite(summary) {
  if (summaryLooksEmpty(summary)) return true;
  if (typeof summary !== "string") return true;
  const normalized = summary.toLowerCase();
  return normalized.includes("sender (untrusted metadata)")
    || normalized.includes("[tool_call:")
    || normalized.includes("[tool_result]")
    || normalized.includes("```json");
}

function buildFallbackCompactionSummary(entries) {
  const facts = collectConversationFacts(entries);
  if (facts.length === 0) return "";

  const userFacts = facts.filter((fact) => fact.role === "user").map((fact) => fact.text);
  const assistantFacts = facts.filter((fact) => fact.role === "assistant").map((fact) => fact.text);
  const allText = facts.map((fact) => fact.text).join("\n");
  const identifiers = extractExactIdentifiers(allText);
  const doneItems = [...new Set([...userFacts, ...assistantFacts])].slice(0, 4);
  const goal = userFacts[0] || assistantFacts[0] || "Preserve continuity for this session.";
  const constraints = userFacts.find((text) => /preserve|exact identifier|compaction/i.test(text)) || "Preserve important exact identifiers from the transcript.";
  const nextStep = userFacts[userFacts.length - 1] || "Continue from the preserved session context.";

  return [
    "## Goal",
    `- ${goal}`,
    "",
    "## Constraints & Preferences",
    `- ${constraints}`,
    "",
    "## Progress",
    "### Done",
    ...doneItems.map((item) => `- [x] ${item}`),
    "",
    "### In Progress",
    "- [ ] None.",
    "",
    "### Blocked",
    "- None.",
    "",
    "## Key Decisions",
    `- **Session continuity**: preserve the important details already established in the conversation.`,
    "",
    "## Next Steps",
    `1. ${nextStep}`,
    "",
    "## Critical Context",
    ...(identifiers.length > 0 ? identifiers.map((identifier) => `- ${identifier}`) : ["- No exact identifiers captured."])
  ].join("\n");
}

function updateLastCompactionEntry(sessionFile, updater) {
  if (!sessionFile || typeof updater !== "function" || !fs.existsSync(sessionFile)) return null;
  const raw = fs.readFileSync(sessionFile, "utf8");
  const lines = raw.split("\n");
  let updatedEntry = null;
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const line = lines[i]?.trim();
    if (!line) continue;
    try {
      const entry = JSON.parse(line);
      if (entry?.type !== "compaction") continue;
      const updated = updater(entry);
      if (!updated || typeof updated !== "object") return null;
      updatedEntry = updated;
      lines[i] = JSON.stringify(updatedEntry);
      break;
    } catch {
      continue;
    }
  }
  if (!updatedEntry) return null;
  fs.writeFileSync(sessionFile, `${lines.filter((line) => line !== undefined).join("\n").replace(/\n+$/u, "")}\n`, "utf8");
  return updatedEntry;
}

function appendFallbackCompactionEntry(sessionFile, entries, summary) {
  if (!sessionFile || !summary || !fs.existsSync(sessionFile) || entries.length === 0) return null;
  const lastEntry = entries[entries.length - 1];
  const firstKeptEntryId = normalizeFirstKeptEntryId(entries, lastEntry?.id || entries[0]?.id || "");
  if (!firstKeptEntryId) return null;
  const compactionEntry = {
    type: "compaction",
    id: crypto.randomUUID().slice(0, 8),
    parentId: lastEntry?.id ?? null,
    timestamp: new Date().toISOString(),
    summary,
    firstKeptEntryId,
    tokensBefore: 0,
    details: {
      readFiles: [],
      modifiedFiles: []
    },
    fromHook: false
  };
  fs.appendFileSync(sessionFile, `${JSON.stringify(compactionEntry)}\n`, "utf8");
  return compactionEntry;
}

function repairLastCompactionEntry(sessionFile, entries, options = {}) {
  const summary = typeof options.summary === "string" && options.summary.trim() ? options.summary : undefined;
  const firstKeptEntryId = normalizeFirstKeptEntryId(entries, options.firstKeptEntryId);
  if (!summary && !firstKeptEntryId) return null;
  return updateLastCompactionEntry(sessionFile, (entry) => {
    const nextEntry = { ...entry };
    if (summary) nextEntry.summary = summary;
    if (firstKeptEntryId) nextEntry.firstKeptEntryId = firstKeptEntryId;
    return nextEntry;
  });
}

export function createScopedMemoryEngine(api, deps = {}) {
  let turnsSincePrune = 0;
  const runPythonImpl = deps.runPython ?? runPython;
  const importCompactRuntimeImpl = deps.importCompactRuntime ?? importCompactRuntime;
  const readTranscriptEntriesImpl = deps.readTranscriptEntries ?? readTranscriptEntries;
  const enqueueAfterTurn = deps.enqueueAfterTurn ?? createAfterTurnQueue(api, deps);

  return {
    info: {
      id: "scoped-memory",
      name: "Scoped Memory",
      version: "2.0.0",
      ownsCompaction: true
    },

    async assemble(params) {
      const scope = scopeFor(params);
      const recentWindow = getRecentMessageWindow(api);
      const assembledMessages = trimRecentMessages(params.messages, recentWindow);
      if (!scope) return { messages: assembledMessages, estimatedTokens: 0 };

      const query = extractLatestUserQuery(params.messages);
      if (!query) return { messages: assembledMessages, estimatedTokens: 0 };

      try {
        const script = path.join(getMemoryRoot(api), "scripts", "context_for_agent.py");
        const args = [
          script,
          "--scope",
          scope,
          "--query",
          query,
          "--top-k",
          String(getTopK(api)),
          "--json",
          "--record-event",
          "--session-id",
          String(params.sessionId || ""),
          "--session-key",
          String(params.sessionKey || "")
        ];
        if (getIncludeMemories(api)) args.push("--include-memories");
        const stdout = (await runPythonImpl(api, args, { timeoutMs: getAssembleTimeoutMs(api) })).trim();
        if (!stdout) return { messages: assembledMessages, estimatedTokens: 0 };
        const payload = JSON.parse(stdout);
        const maxChars = getMaxContextChars(api);
        const contextText = typeof payload.context === "string" ? payload.context : "";
        const context = contextText.length > maxChars ? contextText.slice(0, maxChars) : contextText;
        if (!context) return { messages: assembledMessages, estimatedTokens: 0 };
        return {
          messages: assembledMessages,
          estimatedTokens: 0,
          systemPromptAddition: context
        };
      } catch (error) {
        console.warn("[scoped-memory] assemble failed:", formatError(error));
        return { messages: assembledMessages, estimatedTokens: 0 };
      }
    },

    async afterTurn(params) {
      const scope = scopeFor(params);
      if (!scope || !Array.isArray(params.messages)) return;

      const newMessages = params.messages.slice(params.prePromptMessageCount || 0);
      if (newMessages.length === 0) return;

      try {
        turnsSincePrune += 1;
        const script = path.join(getMemoryRoot(api), "scripts", "after_turn.py");
        const payload = JSON.stringify({ messages: newMessages });
        const args = [
          script,
          "--scope",
          scope,
          "--session-id",
          String(params.sessionId || ""),
          "--session-key",
          String(params.sessionKey || "")
        ];
        if (turnsSincePrune >= getPruneEveryTurns(api)) {
          args.push("--prune");
          turnsSincePrune = 0;
        }
        enqueueAfterTurn(scope, args, payload);
      } catch (error) {
        console.warn("[scoped-memory] afterTurn failed:", formatError(error));
      }
    },

    async compact(params) {
      try {
        const preCompactionEntries = readTranscriptEntriesImpl(params.sessionFile);
        const mod = await importCompactRuntimeImpl();
        if (typeof mod.compactEmbeddedPiSessionDirect !== "function") {
          throw new Error("compact runtime did not export compactEmbeddedPiSessionDirect");
        }
        const runtimeContext = params.runtimeContext ?? {};
        const currentTokenCount = normalizeCurrentTokenCount(runtimeContext, params.currentTokenCount);
        const result = await mod.compactEmbeddedPiSessionDirect({
          ...runtimeContext,
          sessionId: params.sessionId,
          sessionKey: params.sessionKey,
          sessionFile: params.sessionFile,
          tokenBudget: params.tokenBudget,
          ...(currentTokenCount !== undefined ? { currentTokenCount } : {}),
          customInstructions: params.customInstructions,
          force: params.force,
          workspaceDir: runtimeContext.workspaceDir ?? process.cwd()
        });
        const normalizedFirstKeptEntryId = normalizeFirstKeptEntryId(preCompactionEntries, result?.result?.firstKeptEntryId);
        if (result?.ok && result?.compacted && summaryNeedsRewrite(result?.result?.summary)) {
          const fallbackSummary = buildFallbackCompactionSummary(preCompactionEntries);
          const repaired = repairLastCompactionEntry(params.sessionFile, preCompactionEntries, {
            summary: fallbackSummary,
            firstKeptEntryId: normalizedFirstKeptEntryId
          });
          if (repaired) {
            result.result = {
              ...(result.result ?? {}),
              summary: repaired.summary,
              firstKeptEntryId: repaired.firstKeptEntryId
            };
          }
        } else if (result?.ok && result?.compacted && normalizedFirstKeptEntryId && normalizedFirstKeptEntryId !== result?.result?.firstKeptEntryId) {
          const repaired = repairLastCompactionEntry(params.sessionFile, preCompactionEntries, {
            firstKeptEntryId: normalizedFirstKeptEntryId
          });
          if (repaired) {
            result.result = {
              ...(result.result ?? {}),
              firstKeptEntryId: repaired.firstKeptEntryId
            };
          }
        }
        const fallbackReason = String(result?.reason || "");
        if ((!result?.ok || !result?.compacted) && /compaction cancelled|no real conversation messages/i.test(fallbackReason)) {
          const fallbackSummary = buildFallbackCompactionSummary(preCompactionEntries);
          const appended = fallbackSummary ? appendFallbackCompactionEntry(params.sessionFile, preCompactionEntries, fallbackSummary) : null;
          if (appended) {
            return {
              ok: true,
              compacted: true,
              result: {
                summary: appended.summary,
                firstKeptEntryId: appended.firstKeptEntryId,
                tokensBefore: appended.tokensBefore,
                details: appended.details
              }
            };
          }
        }
        return result;
      } catch (error) {
        console.warn("[scoped-memory] compact failed:", formatError(error));
        return { ok: false, compacted: false, reason: formatError(error) };
      }
    }
  };
}

export const __test = {
  normalizeFirstKeptEntryId,
  appendFallbackCompactionEntry,
  repairLastCompactionEntry,
  readTranscriptEntries,
  trimRecentMessages,
  createAfterTurnQueue,
  createScopedMemoryEngine
};

export default function register(api) {
  api.registerContextEngine("scoped-memory", () => createScopedMemoryEngine(api));
}

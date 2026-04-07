import { execFileSync } from "node:child_process";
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

function runPython(api, args, opts = {}) {
  const memoryRoot = getMemoryRoot(api);
  const pythonBin = getPythonBin(api);
  return execFileSync(pythonBin, args, {
    cwd: memoryRoot,
    encoding: "utf8",
    stdio: [opts.stdin ? "pipe" : "ignore", "pipe", "pipe"],
    input: opts.stdin,
    timeout: opts.timeoutMs ?? 30000
  });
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

function rewriteLastCompactionSummary(sessionFile, summary) {
  if (!sessionFile || !summary || !fs.existsSync(sessionFile)) return false;
  const raw = fs.readFileSync(sessionFile, "utf8");
  const lines = raw.split("\n");
  let updated = false;
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const line = lines[i]?.trim();
    if (!line) continue;
    try {
      const entry = JSON.parse(line);
      if (entry?.type !== "compaction") continue;
      entry.summary = summary;
      lines[i] = JSON.stringify(entry);
      updated = true;
      break;
    } catch {
      continue;
    }
  }
  if (!updated) return false;
  fs.writeFileSync(sessionFile, `${lines.filter((line) => line !== undefined).join("\n").replace(/\n+$/u, "")}\n`, "utf8");
  return true;
}

function appendFallbackCompactionEntry(sessionFile, entries, summary) {
  if (!sessionFile || !summary || !fs.existsSync(sessionFile) || entries.length === 0) return null;
  const lastEntry = entries[entries.length - 1];
  const firstKeptEntryId = String(lastEntry?.id || entries[0]?.id || "").trim();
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

export default function register(api) {
  api.registerContextEngine("scoped-memory", () => ({
    info: {
      id: "scoped-memory",
      name: "Scoped Memory",
      version: "0.1.0",
      ownsCompaction: true
    },

    async assemble(params) {
      const scope = scopeFor(params);
      const recentWindow = getRecentMessageWindow(api);
      const assembledMessages = Array.isArray(params.messages) && params.messages.length > recentWindow ? params.messages.slice(-recentWindow) : params.messages;
      if (!scope) return { messages: assembledMessages, estimatedTokens: 0 };

      const query = extractLatestUserQuery(params.messages);
      if (!query) return { messages: assembledMessages, estimatedTokens: 0 };

      try {
        const script = path.join(getMemoryRoot(api), "scripts", "context_for_agent.py");
        const args = [script, "--scope", scope, "--query", query, "--top-k", String(getTopK(api))];
        if (getIncludeMemories(api)) args.push("--include-memories");
        const stdout = runPython(api, args, { timeoutMs: 20000 }).trim();
        if (!stdout) return { messages: assembledMessages, estimatedTokens: 0 };
        const maxChars = getMaxContextChars(api);
        const context = stdout.length > maxChars ? stdout.slice(0, maxChars) : stdout;
        return {
          messages: assembledMessages,
          estimatedTokens: 0,
          systemPromptAddition: context
        };
      } catch (error) {
        console.warn("[scoped-memory] assemble failed:", error instanceof Error ? error.message : String(error));
        return { messages: assembledMessages, estimatedTokens: 0 };
      }
    },

    async afterTurn(params) {
      const scope = scopeFor(params);
      if (!scope || !Array.isArray(params.messages)) return;

      const newMessages = params.messages.slice(params.prePromptMessageCount || 0);
      if (newMessages.length === 0) return;

      try {
        const script = path.join(getMemoryRoot(api), "scripts", "ingest_batch.py");
        const payload = JSON.stringify({ messages: newMessages });
        runPython(
          api,
          [script, "--scope", scope, "--session-id", String(params.sessionId || ""), "--session-key", String(params.sessionKey || "")],
          { stdin: payload, timeoutMs: 120000 }
        );
      } catch (error) {
        console.warn("[scoped-memory] afterTurn failed:", error instanceof Error ? error.message : String(error));
      }
    },

    async compact(params) {
      try {
        const preCompactionEntries = readTranscriptEntries(params.sessionFile);
        const mod = await importCompactRuntime();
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
        if (result?.ok && result?.compacted && summaryNeedsRewrite(result?.result?.summary)) {
          const fallbackSummary = buildFallbackCompactionSummary(preCompactionEntries);
          if (fallbackSummary && rewriteLastCompactionSummary(params.sessionFile, fallbackSummary)) {
            result.result = {
              ...(result.result ?? {}),
              summary: fallbackSummary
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
        console.warn("[scoped-memory] compact failed:", error instanceof Error ? error.message : String(error));
        return { ok: false, compacted: false, reason: error instanceof Error ? error.message : String(error) };
      }
    }
  }));
}

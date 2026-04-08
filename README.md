# OpenClaw Memory System v2.0.0

Agentic Memory is a local-first, scope-isolated, adaptive memory subsystem for OpenClaw.

It keeps OpenClaw's normal conversational behavior intact while attaching a stronger long-term memory layer that can:

- remember relevant prior context by semantic similarity,
- extract durable structured memories from conversation turns,
- reinforce useful memory over time,
- decay stale memory naturally,
- prune low-value noise safely into an archive,
- preserve pinned knowledge regardless of recency,
- stay isolated by session or group scope,
- avoid the transcript and tool-ordering failures that previously destabilized the runtime.

This release is the hardened `2.0.0` architecture.

## What Changed In v2.0.0

Version `2.0.0` is not just a retrieval tweak. It changes the memory system from a basic pgvector lookup into an adaptive memory pipeline.

Major additions:

- compaction metadata repair and transcript hardening,
- structured memory extraction for `fact`, `decision`, `preference`, and `todo`,
- weighted retrieval scoring with semantic similarity, recency decay, importance, and access frequency,
- duplicate suppression at both chunk and memory levels,
- retrieval event tracking,
- post-response feedback reinforcement,
- pinning support,
- archive-based pruning,
- runtime hardening for lower latency and better gateway stability,
- regression and integration tests for the critical failure paths.

## Design Goals

The system is built around five requirements:

1. `Isolation`
Each conversation gets its own `memory_scope`, so memory does not bleed between unrelated sessions, groups, or direct messages.

2. `Durability`
Memory is persisted in PostgreSQL with `pgvector`, not kept only in transient prompt state.

3. `Adaptation`
Useful memory gets stronger when it helps. Stale or unused memory loses weight over time.

4. `Operational Safety`
The plugin must not break OpenClaw's normal tool calling, compaction, or gateway responsiveness.

5. `Minimal Architectural Disruption`
The memory layer attaches to OpenClaw's existing context-engine lifecycle rather than replacing the rest of the runtime.

## High-Level Architecture

There are four main runtime layers:

1. `Storage`
PostgreSQL stores documents, chunks, curated memories, retrieval events, and archived chunks.

2. `Embedding + Retrieval`
Python scripts create embeddings, perform nearest-neighbor lookup with `pgvector`, rerank results, and build a context block for OpenClaw.

3. `Adaptive Memory Logic`
Structured extraction, dedupe, scoring, reinforcement, pinning, and pruning live in the Python memory layer.

4. `OpenClaw Integration`
The plugin under `plugin/` injects memory before answer generation, ingests new turns after response generation, and hardens compaction behavior.

## End-To-End Flow

For a normal OpenClaw turn, the flow is:

1. OpenClaw receives a user message.
2. The `scoped-memory` context engine resolves a `memory_scope` from `sessionKey` or `sessionId`.
3. `assemble()` calls `scripts/context_for_agent.py`.
4. The memory layer embeds the user query.
5. Relevant chunks and curated memories are retrieved from PostgreSQL.
6. Results are reranked using adaptive scoring.
7. A bounded `MEMORY_CONTEXT_START ... MEMORY_CONTEXT_END` block is added to the system prompt.
8. OpenClaw answers normally.
9. `afterTurn()` queues background post-turn processing.
10. `scripts/after_turn.py` runs ingestion, feedback reinforcement, and optional prune work without blocking the gateway event loop.

## Why The Runtime Hardening Matters

Two concrete runtime failures were fixed in this release.

### 1. Tool-call transcript breakage

The plugin previously truncated recent messages with a raw tail slice. That could keep a `toolResult` message while dropping the earlier assistant `toolCall` message it depended on.

That mismatch is what produces errors like:

`400 No tool call found for function call output with call_id ...`

The plugin now preserves complete tool-call/result groups when trimming the recent message window.

### 2. Gateway latency / handshake instability

The original plugin used synchronous Python subprocess execution in critical lifecycle hooks.

That can block the Node.js event loop long enough to contribute to gateway handshake and responsiveness failures.

The plugin now:

- uses async subprocess execution,
- keeps `assemble()` awaited but non-blocking,
- pushes post-turn ingestion/reinforcement/pruning into a per-scope background queue,
- serializes background work per scope so turns do not trample each other.

The result is closer to stock OpenClaw runtime behavior, but with the extended memory system attached.

## Data Model

The schema lives in `sql/schema.sql`.

### `documents`

Source records for ingested content.

Key fields:

- `memory_scope`
- `source`
- `title`
- `metadata`
- `created_at`
- `updated_at`

### `chunks`

Chunked semantic retrieval units derived from documents.

Key fields:

- `document_id`
- `content`
- `chunk_index`
- `embedding`
- `metadata`
- `importance`
- `access_count`
- `last_accessed`
- `pinned`
- `created_at`

### `memories`

Curated structured memory entries.

Supported `kind` values:

- `fact`
- `decision`
- `preference`
- `todo`

Key fields:

- `memory_scope`
- `kind`
- `content`
- `embedding`
- `importance`
- `access_count`
- `metadata`
- `pinned`
- `last_accessed_at`
- `created_at`
- `updated_at`

### `retrieval_events`

Tracks what memory was shown to the model for a given query.

This is the backbone for reinforcement.

Key fields:

- `memory_scope`
- `session_id`
- `session_key`
- `query`
- `chunk_ids`
- `memory_ids`
- `metadata`
- `created_at`
- `evaluated_at`
- `was_helpful`

### `archived_chunks`

Pruned chunk history is archived instead of deleted outright.

This keeps pruning reversible and auditable.

## Scope Isolation

The system is scope-aware by design.

Example scopes:

- `telegram:dm:7054066445`
- `telegram:group:-1001234567890`
- `telegram:group:-1001234567890:session-2026-04-08`
- `agent:main:telegram:group:-5180118754`

Every retrieval and write operation is filtered by `memory_scope`.

That means:

- one group chat does not learn another group's history,
- one test session does not contaminate production memory,
- direct-message preferences can stay separate from shared spaces.

## Retrieval Model

The retrieval layer does more than plain cosine distance.

### Candidate Generation

The memory system first pulls a candidate set from `pgvector` using semantic similarity.

### Adaptive Reranking

Candidates are rescored with these weighted components:

- semantic similarity: `0.6`
- recency score: `0.2`
- adjusted importance: `0.1`
- access frequency: `0.1`

Additional rules:

- pinned entries get a bonus and bypass normal decay pressure,
- noisy tool-like content is penalized,
- tool-result style chunks are deprioritized compared to real user or assistant knowledge.

### Recency Decay

Recency uses exponential decay:

`exp(-lambda * age_days)`

Configured by:

- `RETRIEVAL_DECAY_LAMBDA`

### Access Frequency

Access count is normalized logarithmically so repeatedly useful memories stay relevant without exploding in score.

### Debug Visibility

`scripts/retrieve.py --debug` prints the full score breakdown per result.

## Structured Memory Extraction

The system extracts a small number of stable memory candidates from each ingested message.

Current extraction targets:

- decisions,
- preferences,
- facts.

This logic lives in `src/enrichment.py`.

Examples it is intended to catch:

- `We decided to use provider beta.`
- `Luis prefers Friday deployments.`
- `The release code is beta-77.`

Structured memories are embedded and upserted into `memories` with strong default importance.

## Duplicate Suppression

Noise control is handled in two places.

### Chunk-Level Dedupe

Before inserting a chunk, the system checks whether a semantically similar chunk already exists in the same scope.

Configured by:

- `DUPLICATE_SIMILARITY_THRESHOLD`

### Memory-Level Dedupe

Curated memories only dedupe within the same `kind`.

That matters because a preference and a decision can be semantically similar but should not be merged together.

## Feedback Loop

The feedback loop is what makes the memory system adaptive instead of static.

### Step 1. Retrieval event recording

When `context_for_agent.py` is asked to `--record-event`, it stores the query and the IDs of the chunks and memories shown to the model.

### Step 2. Post-turn evaluation

After the model answers, `reinforce_feedback.py` evaluates the latest pending retrieval event for that scope and session.

### Step 3. Reinforcement

If the response looks helpful:

- `importance += 0.1`
- `access_count += 1`
- `last_accessed` or `last_accessed_at` is updated

If the response looks unhelpful:

- `importance -= 0.05`

The event is then marked evaluated.

This is intentionally heuristic and lightweight. It is designed to be safe, local, and fast enough to run every turn.

## Pinning

Pinning is for knowledge that must remain available even if recency and access patterns would otherwise push it down.

Supported targets:

- chunks
- memories

Command:

```bash
python3 scripts/pin.py --kind memory --id 123 --value true
```

Pinned items:

- are always considered for retrieval,
- get a scoring bonus,
- are not treated like disposable low-value memory.

## Pruning And Archiving

Low-value memory should disappear gradually instead of growing forever.

The prune path moves stale chunks into `archived_chunks` rather than destroying them.

Current archive criteria:

- not pinned,
- importance below threshold,
- zero access count,
- older than configured age.

Configured by:

- `PRUNE_AGE_DAYS`
- `PRUNE_IMPORTANCE_THRESHOLD`

Command:

```bash
python3 scripts/prune.py --scope "agent:main:telegram:group:-5180118754" --json
```

## OpenClaw Plugin Integration

Plugin files:

- `plugin/index.js`
- `plugin/openclaw.plugin.json`

OpenClaw slot wiring:

- plugin id: `scoped-memory`
- slot: `plugins.slots.contextEngine = "scoped-memory"`

### `assemble()`

Responsibilities:

- preserve a bounded recent transcript,
- preserve complete tool-call/result chains,
- retrieve scoped memory context,
- inject the memory block into `systemPromptAddition`.

### `afterTurn()`

Responsibilities:

- queue asynchronous post-turn work,
- ingest the new messages,
- run reinforcement,
- periodically trigger prune.

### `compact()`

Responsibilities:

- delegate to OpenClaw's runtime compaction,
- normalize `firstKeptEntryId` so it always references a real message entry,
- repair broken summaries when compaction output is unusable,
- append a fallback compaction record when the runtime refuses to compact a valid session.

## Project Layout

```text
agentic-memory/
├── plugin/
│   ├── index.js
│   ├── openclaw.plugin.json
│   └── tests/compaction-metadata.test.mjs
├── scripts/
│   ├── after_turn.py
│   ├── context_for_agent.py
│   ├── curate.py
│   ├── ingest.py
│   ├── ingest_batch.py
│   ├── ingest_turn.py
│   ├── init_db.py
│   ├── pin.py
│   ├── prune.py
│   ├── reinforce_feedback.py
│   ├── retrieve.py
│   └── test_all.sh
├── sql/
│   └── schema.sql
├── src/
│   ├── chunking.py
│   ├── config.py
│   ├── db.py
│   ├── embeddings.py
│   ├── enrichment.py
│   ├── retrieval.py
│   └── scope.py
└── tests/
    ├── test_memory_integration.py
    └── test_retrieval_and_enrichment.py
```

## Requirements

- PostgreSQL 14+
- `pgvector`
- Python 3.10+
- Node.js for the OpenClaw plugin side

Default embeddings use local `fastembed` with `BAAI/bge-small-en-v1.5`.

## Installation

### 1. Install Python dependencies

```bash
python3 -m pip install -r requirements.txt --break-system-packages
```

### 2. Configure environment

Copy the template:

```bash
cp .env.example .env
```

Important variables:

- `MEMORY_DB_DSN`
- `EMBEDDING_PROVIDER`
- `FASTEMBED_MODEL`
- `OLLAMA_BASE_URL`
- `OLLAMA_EMBED_MODEL`
- `EMBEDDING_DIM`
- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `DEFAULT_TOP_K`
- `RETRIEVAL_DECAY_LAMBDA`
- `DUPLICATE_SIMILARITY_THRESHOLD`
- `PRUNE_AGE_DAYS`
- `PRUNE_IMPORTANCE_THRESHOLD`

### 3. Initialize the database

```bash
python3 scripts/init_db.py
```

## Core Commands

### Ingest a file

```bash
python3 scripts/ingest.py --scope "telegram:dm:7054066445" --source notes --title "Project Notes" --file ./samples/notes.txt
```

### Ingest a live conversation turn

```bash
python3 scripts/ingest_turn.py \
  --scope "telegram:group:-1001234567890:session-abc" \
  --conversation-id "group--1001234567890" \
  --turn-id "1712459022" \
  --role user \
  --text "We tried approach A and it failed with timeout."
```

### Retrieve memory

```bash
python3 scripts/retrieve.py --scope "telegram:dm:7054066445" --query "what did we decide about the embedding model?" --include-memories --debug
```

### Build OpenClaw context manually

```bash
python3 scripts/context_for_agent.py --scope "agent:main:test" --query "what should I remember?" --include-memories --json
```

### Pin a memory

```bash
python3 scripts/pin.py --kind memory --id 123 --value true
```

### Prune stale chunks

```bash
python3 scripts/prune.py --scope "agent:main:test" --json
```

## Testing

There are three test layers in `2.0.0`.

### 1. Python unit tests

These cover scoring, structured extraction, and pure memory logic.

### 2. Python integration tests

These cover real DB-backed flows, including:

- post-turn ingestion,
- retrieval event reinforcement,
- dedupe,
- pinning,
- prune archiving.

### 3. Plugin regression tests

These cover the OpenClaw integration layer, including:

- compaction metadata repair,
- tool-call/result window preservation,
- per-scope after-turn queue serialization.

Run the full suite:

```bash
./scripts/test_all.sh
```

Run Python tests only:

```bash
python3 -m unittest discover -s tests -v
```

Run plugin tests only:

```bash
npm --prefix plugin test
```

## Verified Behaviors In This Release

The current implementation has been validated for all of the following:

- broken compaction metadata is repaired,
- fallback compaction entries always reference valid message IDs,
- recent message trimming preserves tool-call/result pairs,
- retrieval scoring reranks by relevance instead of pure vector distance,
- duplicate transcript chunks are skipped,
- structured decisions, preferences, and facts are extracted,
- retrieval events are recorded,
- helpful responses reinforce retrieved memory,
- pinned memories remain retrievable on unrelated queries,
- stale low-value chunks are archived out of the active store,
- gateway startup and live status recover cleanly after config/service repair.

## Troubleshooting

### Gateway or CLI says config is invalid

Run:

```bash
openclaw doctor --fix --non-interactive --yes
```

### Retrieval works but memory feels noisy

Tune:

- `DUPLICATE_SIMILARITY_THRESHOLD`
- `RETRIEVAL_DECAY_LAMBDA`
- `PRUNE_IMPORTANCE_THRESHOLD`

### Memory context is too large

Reduce:

- plugin `topK`
- plugin `maxContextChars`
- plugin `recentMessageWindow`

### Post-turn work feels too aggressive

Tune plugin config:

- `pruneEveryTurns`
- `assembleTimeoutMs`
- `afterTurnTimeoutMs`

## Notes

- The plugin is designed to preserve OpenClaw's normal conversation behavior first, then enrich it with memory.
- Archived chunks are intentionally retained for auditability.
- The current feedback loop is heuristic, fast, and local. It is intentionally simpler than a full external evaluator pipeline.
- The system is local-first by default. No external vector DB is required.

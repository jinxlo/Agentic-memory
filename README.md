# Agentic Memory for OpenClaw

Agentic Memory is a local-first semantic memory system for OpenClaw.

It was built to solve a practical problem: normal chat context is finite, long sessions get compacted, and important details can be lost or buried. This project adds a durable, scoped memory layer so OpenClaw can preserve useful continuity across long conversations without leaking context between unrelated sessions.

It combines:

- PostgreSQL for durable storage
- `pgvector` for semantic similarity search
- local embeddings via `fastembed` by default
- a custom OpenClaw `context-engine` plugin for runtime integration
- ingestion, retrieval, and curation scripts for standalone usage

## Why This Exists

OpenClaw already has a strong runtime model, but long-running agent sessions still face common memory problems:

- the active context window is limited
- compaction may summarize away exact details that matter later
- different sessions and groups need strict isolation
- retrieval quality suffers if raw tool noise gets mixed with actual conversation

This project was made to address those problems directly.

The design goals were:

1. Keep memory local and inspectable
2. Preserve strict scope isolation between sessions and groups
3. Retrieve relevant past context before answering
4. Persist new information after each turn automatically
5. Survive OpenClaw compaction without losing critical identifiers or session facts
6. Remain simple enough to install, audit, and extend

## What It Does

When wired into OpenClaw, this system changes the runtime flow in a few important ways:

1. Before the model answers, it retrieves relevant semantic memory for the current scope
2. It injects that memory into the prompt as additional context
3. After the turn finishes, it ingests the new user and assistant messages into Postgres
4. During compaction, it delegates to OpenClaw's compaction runtime and repairs bad summaries when needed

The result is a memory layer that behaves like durable scoped recall rather than a fragile prompt-only buffer.

## Key Features

- Scoped semantic memory per session or group
- Local embeddings by default
- Postgres + `pgvector` storage
- Prompt-time semantic retrieval
- Automatic post-turn ingestion
- Optional curated long-term memory layer
- Compaction-safe session continuity
- Retrieval reranking to reduce noisy tool-result pollution

## What "Scoped" Means

Memory is partitioned by `memory_scope`.

In the OpenClaw plugin, the scope defaults to:

- `sessionKey` if available
- otherwise `sessionId`

That means:

- one direct chat does not leak into another
- one group chat does not leak into another
- test sessions remain isolated from production sessions
- reusing the same session key preserves continuity for that exact session

Examples:

- `agent:main:test-memory-rpc-16`
- `telegram:dm:7054066445`
- `telegram:group:-1001234567890`
- `telegram:group:-1001234567890:session-2026-04-07`

## Repository Structure

```text
Agentic-memory/
├── .env.example
├── .gitignore
├── docker-compose.yml
├── README.md
├── requirements.txt
├── plugin/
│   ├── index.js
│   ├── openclaw.plugin.json
│   └── package.json
├── scripts/
│   ├── context_for_agent.py
│   ├── curate.py
│   ├── ingest.py
│   ├── ingest_batch.py
│   ├── ingest_turn.py
│   ├── init_db.py
│   └── retrieve.py
├── sql/
│   └── schema.sql
└── src/
    ├── __init__.py
    ├── chunking.py
    ├── config.py
    ├── db.py
    ├── embeddings.py
    ├── retrieval.py
    └── scope.py
```

## High-Level Architecture

There are two major parts:

1. The Python memory backend
2. The OpenClaw plugin bridge

### 1. Python Memory Backend

This handles:

- chunking text
- generating embeddings
- writing and reading Postgres records
- retrieving and reranking candidates
- curating optional durable memories

### 2. OpenClaw Plugin Bridge

The plugin in `plugin/index.js` integrates the backend into OpenClaw's lifecycle using a custom `context-engine`.

It implements:

- `assemble()`
- `afterTurn()`
- `compact()`

This is the correct integration point because OpenClaw awaits those lifecycle hooks at the right times.

## Runtime Flow

### Before Answering: `assemble()`

`assemble()` runs before the model is prompted.

It does the following:

1. determines the current scope from `sessionKey` or `sessionId`
2. keeps only a bounded recent message window to avoid excessive prompt growth
3. extracts the latest user query
4. calls `scripts/context_for_agent.py`
5. injects the resulting memory block into the prompt as `systemPromptAddition`

This is what gives the model relevant historical context from the same scope before it responds.

### After Answering: `afterTurn()`

`afterTurn()` runs after the model turn finishes.

It does the following:

1. computes which transcript messages are new for this turn
2. serializes those messages to JSON
3. calls `scripts/ingest_batch.py`
4. stores cleaned user and assistant text into Postgres

This is what makes memory durable over time.

### During Compaction: `compact()`

`compact()` delegates to OpenClaw's own compaction runtime and then repairs failure modes that showed up in real testing.

It does the following:

1. reads the pre-compaction transcript
2. calls OpenClaw's internal compaction runtime
3. if the generated summary is empty or noisy, rewrites the persisted compaction summary
4. if compaction is canceled for a short session but real conversation exists, appends a fallback compaction entry

This is important because compaction can otherwise lose exact identifiers or produce unusable summaries.

## Data Model

The storage schema lives in `sql/schema.sql`.

### `documents`

Source records and their metadata.

Columns:

- `memory_scope`
- `source`
- `title`
- `metadata`

The unique key is:

- `(memory_scope, source, title)`

This allows idempotent upserts for the same logical document inside a scope.

### `chunks`

Chunked text fragments derived from documents.

Columns:

- `document_id`
- `content`
- `chunk_index`
- `embedding`
- `metadata`

These are the main semantic retrieval units.

### `memories`

Optional curated long-term memory entries.

Supported kinds:

- `fact`
- `decision`
- `preference`
- `todo`

These can be retrieved alongside chunk results for more stable long-term recall.

## Embedding Strategy

By default, embeddings are generated locally with:

- `fastembed`
- model: `BAAI/bge-small-en-v1.5`

This keeps the system local-first and easy to run without an external embedding API.

Ollama is also supported if preferred.

Configured via `.env`:

```dotenv
EMBEDDING_PROVIDER=fastembed
FASTEMBED_MODEL=BAAI/bge-small-en-v1.5
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
EMBEDDING_DIM=384
```

## Retrieval Strategy

Semantic retrieval alone is often not enough for good conversational memory quality.

This project improves retrieval in two ways:

1. overfetches candidates from pgvector
2. reranks results using semantic score, lexical overlap, and noise penalties

Noise penalties reduce the chance that these dominate the result set:

- tool-call heavy content
- tool-result-like content
- non-conversational transcript noise
- compaction status artifacts

This was added because raw vector search can surface technically similar but practically useless chunks.

## Transcript Cleaning Strategy

Conversation transcripts often contain wrappers that are useful for runtime bookkeeping but bad for memory quality.

The ingestion path removes or ignores:

- `Sender (untrusted metadata)` wrappers
- `[[reply_to_current]]` and similar markers
- `System: [...] Compacted ...` prefixes
- tool-only payloads
- `toolResult` content
- compaction status messages like `⚙️ Compacted`

This keeps memory focused on actual conversation semantics instead of transport artifacts.

## Compaction Design

Compaction was one of the main reasons this project had to exist in this form.

During development, several real issues showed up:

- short sessions could be canceled during compaction
- OpenClaw could emit summaries that claimed the conversation was empty when it was not
- summaries could preserve tool-call or metadata noise instead of the actual conversation

The plugin now handles those cases by:

- detecting empty summaries
- detecting noisy summaries
- rebuilding a cleaner summary from pre-compaction transcript entries
- writing a fallback `compaction` entry when delegated compaction cancels despite real conversation content

That means compaction continuity is now much more reliable.

## Installation

## 1. Clone the repository

```bash
git clone https://github.com/jinxlo/Agentic-memory.git
cd Agentic-memory
```

## 2. Install Python dependencies

```bash
python3 -m pip install -r requirements.txt
```

If your environment requires it, use a virtualenv.

## 3. Start Postgres + pgvector

```bash
docker compose up -d
```

The included `docker-compose.yml` exposes Postgres on `127.0.0.1:5436`.

## 4. Create `.env`

```bash
cp .env.example .env
```

Recommended config when using the included Docker Compose service:

```dotenv
MEMORY_DB_DSN=postgresql://postgres:postgres@127.0.0.1:5436/agentic_memory
EMBEDDING_PROVIDER=fastembed
FASTEMBED_MODEL=BAAI/bge-small-en-v1.5
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
EMBEDDING_DIM=384
CHUNK_SIZE=1200
CHUNK_OVERLAP=200
DEFAULT_TOP_K=10
```

## 5. Initialize the database

```bash
python3 scripts/init_db.py
```

## OpenClaw Plugin Setup

This project ships with an OpenClaw context-engine plugin in `plugin/`.

To enable it, point your OpenClaw config at the plugin and select it in the `contextEngine` slot.

Example `openclaw.json` snippet:

```json
{
  "plugins": {
    "slots": {
      "contextEngine": "scoped-memory"
    },
    "entries": {
      "scoped-memory": {
        "path": "/absolute/path/to/Agentic-memory/plugin",
        "config": {
          "memoryRoot": "/absolute/path/to/Agentic-memory",
          "pythonBin": "python3",
          "topK": 8,
          "includeMemories": true,
          "maxContextChars": 12000,
          "recentMessageWindow": 20
        }
      }
    }
  },
  "agents": {
    "defaults": {
      "compaction": {
        "recentTurnsPreserve": 0
      }
    }
  }
}
```

### Plugin Config Fields

- `memoryRoot`: repository root used to locate scripts and `.env`
- `pythonBin`: Python interpreter to run the scripts
- `topK`: retrieval result count passed into memory context building
- `includeMemories`: whether curated memories should be retrieved too
- `maxContextChars`: hard cap for injected context length
- `recentMessageWindow`: number of recent transcript messages left in the active prompt window

## Standalone Usage

### Ingest a single file

```bash
python3 scripts/ingest.py \
  --scope "telegram:dm:7054066445" \
  --source notes \
  --title "Project Notes" \
  --file ./samples/notes.txt
```

### Ingest a directory

```bash
python3 scripts/ingest.py \
  --scope "telegram:group:-1001234567890" \
  --source docs \
  --dir ./samples
```

### Ingest one chat turn

```bash
python3 scripts/ingest_turn.py \
  --scope "telegram:group:-1001234567890:session-abc" \
  --conversation-id "group--1001234567890" \
  --turn-id "1712459022" \
  --role user \
  --text "We tried approach A and it failed with timeout."
```

### Retrieve semantic memory

```bash
python3 scripts/retrieve.py \
  --scope "telegram:dm:7054066445" \
  --query "what did we decide about the embedding model?" \
  --top-k 10
```

### Retrieve with curated memories

```bash
python3 scripts/retrieve.py \
  --scope "telegram:dm:7054066445" \
  --query "what does Luis prefer for deployment" \
  --include-memories
```

### Build a prompt memory block

```bash
python3 scripts/context_for_agent.py \
  --scope "telegram:group:-100123:session-a" \
  --query "<incoming user message>" \
  --include-memories
```

### Curate long-term memories

```bash
python3 scripts/curate.py \
  --scope "telegram:dm:7054066445" \
  --source notes \
  --limit 200
```

## How to Think About the System

This is not a single monolithic "AI memory" blob.

It is a pipeline:

1. conversation happens
2. relevant text is cleaned and chunked
3. chunks are embedded locally
4. embeddings are stored in Postgres
5. later user queries are embedded too
6. nearest chunks are retrieved and reranked
7. the best scoped context is injected into the prompt

That separation is intentional. It makes the system inspectable, debuggable, and replaceable.

## What Was Tested

The working implementation was validated in real OpenClaw sessions with fresh scopes.

Verified behaviors:

- per-session scope isolation
- post-turn ingestion
- semantic retrieval on fresh scopes
- clean memory context injection
- short-session compaction
- compaction fallback when default compaction cancels
- compaction summary rewrite when default summaries are noisy or empty
- post-compaction recall of exact identifiers

Examples used in testing included exact marker recall after compaction, such as:

- `amber-kite-902`
- `copper-moon-418`
- `cedar-star-512`

## Limitations

- this repo does not bundle OpenClaw itself
- it assumes an OpenClaw build that supports custom context-engine plugins
- it does not yet include a packaged test suite in the repository
- retrieval quality is intentionally simple and pragmatic, not a full learned reranker
- there is no license file yet

## Suggested Next Improvements

- add automated tests for retrieval, sanitization, and compaction fallback behavior
- add a migration strategy for schema evolution
- add support for configurable rerank weights
- add a packaged install command or Makefile
- add support for additional embedding providers

## Troubleshooting

### No memory results appear

- confirm `.env` points to the correct database
- confirm `python3 scripts/init_db.py` was run successfully
- confirm the same scope is being used for ingest and retrieve

### OpenClaw is not using the plugin

- confirm `plugins.slots.contextEngine` is set to `scoped-memory`
- confirm the plugin path points to `plugin/`
- confirm `memoryRoot` points to the repository root

### Results look noisy

- check whether the scope contains older chunks created before the current sanitization rules
- re-ingest or use a fresh scope for clean data

### Docker Postgres connection fails

- confirm the Compose stack is running
- confirm `.env` uses port `5436` when using the bundled container

## Security Notes

- keep `.env` out of version control
- do not commit secrets or private DSNs
- memory stays local unless you deliberately expose the database

## License

No license file has been added yet. Add one before distributing the project under a chosen open source license.

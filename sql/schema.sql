CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
  id BIGSERIAL PRIMARY KEY,
  memory_scope TEXT NOT NULL,
  source TEXT NOT NULL,
  title TEXT NOT NULL,
  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (memory_scope, source, title)
);

CREATE TABLE IF NOT EXISTS chunks (
  id BIGSERIAL PRIMARY KEY,
  document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  content TEXT NOT NULL,
  chunk_index INT NOT NULL,
  embedding VECTOR(__EMBEDDING_DIM__) NOT NULL,
  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  importance REAL NOT NULL DEFAULT 0.5,
  access_count INT NOT NULL DEFAULT 0,
  last_accessed TIMESTAMPTZ,
  pinned BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (document_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS memories (
  id BIGSERIAL PRIMARY KEY,
  memory_scope TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('fact', 'decision', 'preference', 'todo')),
  content TEXT NOT NULL,
  embedding VECTOR(__EMBEDDING_DIM__) NOT NULL,
  importance REAL NOT NULL DEFAULT 0.5,
  access_count INT NOT NULL DEFAULT 0,
  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  pinned BOOLEAN NOT NULL DEFAULT FALSE,
  last_accessed_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS archived_chunks (
  id BIGSERIAL PRIMARY KEY,
  original_chunk_id BIGINT NOT NULL,
  document_id BIGINT NOT NULL,
  memory_scope TEXT NOT NULL,
  source TEXT NOT NULL,
  title TEXT NOT NULL,
  content TEXT NOT NULL,
  chunk_index INT NOT NULL,
  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  importance REAL NOT NULL DEFAULT 0.5,
  access_count INT NOT NULL DEFAULT 0,
  last_accessed TIMESTAMPTZ,
  pinned BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ NOT NULL,
  archived_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  archive_reason TEXT NOT NULL DEFAULT 'pruned'
);

CREATE TABLE IF NOT EXISTS retrieval_events (
  id BIGSERIAL PRIMARY KEY,
  memory_scope TEXT NOT NULL,
  session_id TEXT,
  session_key TEXT,
  query TEXT NOT NULL,
  chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::bigint[],
  memory_ids BIGINT[] NOT NULL DEFAULT '{}'::bigint[],
  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  evaluated_at TIMESTAMPTZ,
  was_helpful BOOLEAN
);

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS importance REAL NOT NULL DEFAULT 0.5;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS access_count INT NOT NULL DEFAULT 0;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS last_accessed TIMESTAMPTZ;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS pinned BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE memories ADD COLUMN IF NOT EXISTS access_count INT NOT NULL DEFAULT 0;
ALTER TABLE memories ADD COLUMN IF NOT EXISTS pinned BOOLEAN NOT NULL DEFAULT FALSE;

CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source);
CREATE INDEX IF NOT EXISTS idx_documents_scope ON documents(memory_scope);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_access_count ON chunks(access_count);
CREATE INDEX IF NOT EXISTS idx_chunks_pinned ON chunks(pinned);
CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);
CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(memory_scope);
CREATE INDEX IF NOT EXISTS idx_memories_pinned ON memories(pinned);
CREATE INDEX IF NOT EXISTS idx_archived_chunks_scope ON archived_chunks(memory_scope);
CREATE INDEX IF NOT EXISTS idx_retrieval_events_scope_session ON retrieval_events(memory_scope, session_key, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_cosine
  ON chunks USING ivfflat (embedding vector_cosine_ops)
  WITH (lists = 100);

CREATE INDEX IF NOT EXISTS idx_memories_embedding_cosine
  ON memories USING ivfflat (embedding vector_cosine_ops)
  WITH (lists = 100);

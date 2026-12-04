-- Vector store schema for Supabase (Postgres + pgvector).
-- backend/rag/store.py applies this automatically on startup; you can also paste it into the SQL editor.
create extension if not exists vector;

create table if not exists chunks (
  id        text primary key,               -- "{paper_id}_{chunk_index}"
  paper_id  text not null,
  title     text,
  page      int,
  source    text not null,                  -- 'library' | 'upload'
  owner_id  text not null default 'public',
  content   text not null,
  embedding halfvec(384) not null,          -- all-MiniLM-L6-v2, normalized
  metadata  jsonb not null default '{}'     -- arxiv_id, field, category, year, ...
);

create index if not exists chunks_paper_id_idx on chunks (paper_id);
create index if not exists chunks_owner_idx on chunks (owner_id);
create index if not exists chunks_embedding_idx on chunks using hnsw (embedding halfvec_cosine_ops);

-- No policies on purpose: blocks access through Supabase's public REST API (anon key).
-- The backend connects as the postgres role, which bypasses RLS.
alter table chunks enable row level security;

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

-- User accounts, preferences and saved chats. backend/app/accounts.py applies these automatically.
create table if not exists users (
  id            uuid primary key default gen_random_uuid(),
  username      text unique not null,
  password_hash text not null,                -- bcrypt; passwords are never stored in plain text
  created_at    timestamptz not null default now()
);

create table if not exists user_preferences (
  user_id uuid primary key references users(id) on delete cascade,
  prefs   jsonb not null default '{}'         -- fields, year_range, k, rerank
);

create table if not exists conversations (
  id         uuid primary key default gen_random_uuid(),
  user_id    uuid not null references users(id) on delete cascade,
  title      text not null default 'New chat',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists messages (
  id              bigserial primary key,
  conversation_id uuid not null references conversations(id) on delete cascade,
  role            text not null check (role in ('user', 'assistant')),
  content         text not null,
  citations       jsonb not null default '[]',  -- short source summaries only (no chunk text) to save space
  created_at      timestamptz not null default now()
);

create index if not exists conversations_user_idx on conversations (user_id, updated_at desc);
create index if not exists messages_conversation_idx on messages (conversation_id, id);

alter table users enable row level security;
alter table user_preferences enable row level security;
alter table conversations enable row level security;
alter table messages enable row level security;

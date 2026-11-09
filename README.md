# Paper-Pro
RAG-powered AI assistant for exploring and querying scholarly papers.

## Setup
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and set `PAPERPRO_DATABASE_URL` to the Supabase Session pooler connection string.
3. The paper library's vectors are stored in Supabase (Postgres + pgvector), so you don't need to run `build_library` or re-embed anything. The `chunks` table is created automatically the first time `backend.rag.store` is imported. Its schema is in [backend/db/schema.sql](backend/db/schema.sql).

## Maintainer scripts
- `python -m backend.rag.build_library`: samples arXiv, then downloads and embeds papers into Supabase.
- `python -m backend.scripts.migrate_chroma_to_supabase`: one-time copy of an old local Chroma DB (`data/chroma_db`) into Supabase.
- `pytest backend/tests`: runs against a separate `chunks_test` table.

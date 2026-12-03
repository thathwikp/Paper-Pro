# Paper-Pro
RAG-powered AI assistant for exploring and querying scholarly papers.

## Setup
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and set `PAPERPRO_DATABASE_URL` to the Supabase Session pooler connection string.
3. The paper library's vectors are stored in Supabase (Postgres + pgvector), so you don't need to run `build_library` or re-embed anything. The `chunks` table is created automatically the first time `backend.rag.store` is imported. Its schema is in [backend/db/schema.sql](backend/db/schema.sql).

## Maintainer scripts
- `python -m backend.rag.build_library`: samples arXiv, then downloads and embeds papers into Supabase.
- `python -m backend.scripts.migrate_chroma_to_supabase`: one-time copy of an old local Chroma DB (`data/chroma_db`) into Supabase.
- `python -m backend.scripts.backfill_reference_flags [--threshold 12] [--apply]`: tags bibliography chunks with `metadata.is_reference` so search skips them. Without `--apply` it's a dry run that only reports counts and samples. Newly ingested PDFs are tagged automatically.
- `python -m backend.scripts.eval_retrieval [--rerank] [--max-per-paper N] [--label NAME]`: measures retrieval quality on `backend/eval/retrieval_questions.jsonl` and appends the result to `backend/eval/results.csv`.
- `pytest backend/tests`: runs against a separate `chunks_test` table.

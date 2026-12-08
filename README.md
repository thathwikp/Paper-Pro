# Paper Pro
A personalized research assistant that answers questions about scholarly papers, with citations, using retrieval-augmented generation (RAG).

- **Author:** Thathwik Podugu
- **Course:** CIS 4626 Introduction to Deep Learning and Large Language Models, Temple University
- **Domain:** Academic research and tutoring. Paper Pro explains findings from 1,485 arXiv papers at the reader's level (middle school to expert) and in their preferred style (direct explanation or the Feynman technique).

## Features
- **Answers grounded in papers:** every claim cites a numbered source, and the Sources list links to the arXiv paper and page.
- **Says "not covered" instead of guessing:** if the library has nothing relevant, a relevance gate stops the question before the LLM is called.
- **Personalized answers:** each user's **Answer style** (audience education level, explanation style, answer length) is written into the system prompt.
- **Search & model settings:** fields, publication years, number of sources, cross-encoder reranking and LLM temperature.
- **Follow-up refinement:** ask "make it simpler" or "explain the second point in more detail". The app rewrites the follow-up into a standalone question for search and keeps the previous answer's sources with the same [n] numbers.
- **Add your own papers:** in the sidebar's **📚 Add & manage papers** panel, add a paper by arXiv ID or link (title, year and field come from arXiv) or upload a PDF and enter its title, field and year. Added papers are private to you and searched along with the library. Limits: 20 papers per user, 25 MB and 150 pages per PDF ([backend/rag/uploads.py](backend/rag/uploads.py)).
- **Accounts:** sign up and log in; chats and preferences are saved per user and reload on the next login.
- **Prompt inspector:** a panel on the right, opened with **🔍 Show prompt**, shows each turn's follow-up rewrite, retrieval result, full system and user prompts, and token counts (estimated and as counted by Gemini).

## Architecture
```mermaid
flowchart TD
    UI["① Streamlit UI (frontend/app.py)<br/>login · Answer style & Search settings · chat box · answer + sources · prompt inspector"]
    UI -->|question + preferences + chat history| RW
    subgraph PE["② Prompt engineering (backend/prompts/templates.py, backend/rag/generate.py)"]
        RW["Follow-up rewrite (Gemini, few-shot, JSON)<br/>'what are its limitations?' → standalone question"]
        SP["System prompt: role + grounding rules<br/>+ audience + explanation style + length"]
        UP["User prompt: numbered sources + question<br/>+ length reminder"]
    end
    RW --> RET
    subgraph RAG["③ RAG (backend/rag/)"]
        RET["Embed query (all-MiniLM-L6-v2)"] --> VS[("Supabase Postgres + pgvector<br/>118k chunks, HNSW index")]
        VS --> RR["Cross-encoder rerank<br/>+ per-paper cap + neighbour context"]
        RR --> GATE{"Relevance gate"}
    end
    GATE -->|nothing relevant| NC["'Not covered' reply (no LLM call)"]
    GATE -->|sources + previous answer's sources| SP & UP
    SP & UP --> LLM["④ Gemini API (gemini-3.5-flash-lite), streamed"]
    LLM --> OUT["⑤ Answer with [n] citations → saved to chat → user follow-up"]
    OUT -.->|iterate| UI
    UI <-->|users, preferences, chats, messages| DB[("Supabase Postgres<br/>bcrypt password hashes")]
```

1. **UI:** Streamlit. The sidebar holds the chat list and the two preference panels; the main area is a chat thread.
2. **Prompt engineering:** all prompt text is in [backend/prompts/templates.py](backend/prompts/templates.py). [backend/rag/generate.py](backend/rag/generate.py) assembles it in `prepare_answer`: the follow-up rewrite, retrieval, carried-over sources, then the system and user prompts.
3. **RAG:** PDFs are split into chunks ([ingest.py](backend/rag/ingest.py)) and embedded into Supabase pgvector ([store.py](backend/rag/store.py)). [retrieve.py](backend/rag/retrieve.py) runs the vector search, then cross-encoder reranking ([rerank.py](backend/rag/rerank.py)), the per-paper diversity cap, neighbour context and the relevance gate. Retrieval eval: hit@1 0.95, MRR 0.968 (`backend/eval/results.csv`).
4. **LLM:** Gemini through the `google-genai` SDK, streamed to the UI.
5. **Accounts and chat history:** [backend/app/accounts.py](backend/app/accounts.py). Tables are defined in [backend/db/schema.sql](backend/db/schema.sql) and created automatically.

## Quickstart
Requires Python 3.11+.
1. Create and activate a virtual environment:
   `python -m venv .venv`, then `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (macOS/Linux).
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in:
   - `PAPERPRO_DATABASE_URL`: the Supabase Session pooler connection string.
   - `GEMINI_API_KEY`: a free key from https://aistudio.google.com/apikey.
   - `GEMINI_MODEL` (optional): overrides the default `gemini-3.5-flash-lite`.=
4. From the project root, run `streamlit run frontend/app.py` and open http://localhost:8501. The first start downloads two small models (about 200 MB) and takes a minute.

The paper library is already embedded in Supabase, so you don't need to run `build_library` or re-embed anything. All tables are created automatically on first start.

## Folder structure
```
frontend/app.py            Streamlit app (UI)
backend/app/accounts.py    users, login, preferences, saved chats
backend/prompts/           prompt templates (system, user, follow-up rewrite with few-shot examples)
backend/rag/               RAG pipeline: ingest, store, retrieve, rerank, generate, build_library, uploads
backend/db/schema.sql      database schema
backend/eval/              retrieval evaluation questions and results
backend/scripts/           maintenance and evaluation scripts
backend/tests/             pytest suite
docs/issues_log.md         problems hit during development and how they were fixed
requirements.txt           Python dependencies
```

## Maintainer scripts
- `python -m backend.rag.build_library`: samples arXiv, then downloads and embeds papers into Supabase.
- `python -m backend.scripts.migrate_chroma_to_supabase`: one-time copy of an old local Chroma DB (`data/chroma_db`) into Supabase.
- `python -m backend.scripts.backfill_reference_flags [--threshold 12] [--apply]`: tags bibliography chunks with `metadata.is_reference` so search skips them. Without `--apply` it's a dry run that only reports counts and samples. Newly ingested PDFs are tagged automatically.
- `python -m backend.scripts.eval_retrieval [--rerank] [--max-per-paper N] [--label NAME]`: measures retrieval quality on `backend/eval/retrieval_questions.jsonl` and appends the result to `backend/eval/results.csv`.
- `pytest backend/tests`: runs the test suite. Retrieval tests use a separate `chunks_test` table, and account tests create throwaway users and delete them afterwards.

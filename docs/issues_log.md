# PaperPro: Issues Log

A running record of problems hit while building and testing PaperPro: what went wrong, why, how it was fixed, and what to remember. Newest entries go at the bottom of each section.

Format: **Symptom → Cause → Fix → Lesson**

---

## Storage and ingestion

### 1. A local Chroma DB couldn't be shared (Nov 9)
- **Symptom:** `build_library.py` produced a local `data/chroma_db/` folder. Anyone else running the project would have to download it from the repo or re-embed every paper.
- **Cause:** Chroma stores data on local disk. It isn't a shared, hosted database.
- **Fix:** Moved to Supabase (Postgres + pgvector). [migrate_chroma_to_supabase.py](../backend/scripts/migrate_chroma_to_supabase.py) copied the existing embeddings across, so nothing had to be re-embedded.
- **Lesson:** Choose where the data will live before ingesting a large corpus.

### 2. NUL bytes rejected by Postgres (Dec 1)
- **Symptom:** Inserts failed partway through the migration on certain papers.
- **Cause:** PDF text extraction sometimes produces `\x00` characters. Postgres `text`/`jsonb` columns can't store them, but Chroma had accepted them.
- **Fix:** `_strip_nul()` in [store.py](../backend/rag/store.py) removes them from chunk text and metadata before insert.
- **Lesson:** PDF extraction output is dirty. Sanitize it at the boundary where it enters the database.

### 3. The Supabase "Project URL" is not the database URL
- **Symptom:** The link shown under the project name in the Supabase dashboard didn't work as `PAPERPRO_DATABASE_URL`.
- **Cause:** That link is the REST/API URL. psycopg needs a Postgres connection string.
- **Fix:** Use the **Session pooler** connection string from Connect → Connection string. The format is in `.env.example`.

### 4. "Connection is closed" in the notebook (Step 1)
- **Symptom:** After a notebook sat idle for a while, the next `retrieve()` call raised `psycopg.OperationalError: the connection is closed`.
- **Cause:** Supabase (and its pooler) drops idle connections. `store.py` opened one global connection at import time and never checked it again.
- **Fix:**
  - `get_connection()` reopens the connection when it is closed.
  - The `@_retry_on_disconnect` decorator reconnects and retries a failed call once.
  - TCP keepalives make dropped connections less likely.
  - This is safe to retry because every write is idempotent (`on conflict do nothing`).
- **Testing note:** Killing the session server-side with `pg_terminate_backend` didn't work through the pooler (it returned False). The test simulates the drop with a monkeypatch instead (`test_reconnects_after_dropped_connection`).
- **Lesson:** Long-lived clients like notebooks and servers must expect a remote database connection to die.

---

## Retrieval

### 5. A filtered search returned fewer than k results, or none (Step 3)
- **Symptom:** `retrieve(q, k=10, fields=["Economics"])` could return 0 rows even though the field had plenty of chunks. In the demo it returned 0 of 10.
- **Cause:** HNSW collects about 40 nearest candidates (`hnsw.ef_search`) first and applies the `WHERE` filter afterwards. If none of those 40 match the filter, nothing comes back.
- **Fix:** `set hnsw.iterative_scan = relaxed_order` (pgvector ≥ 0.8) keeps scanning until k rows pass the filter. `relaxed_order` can return rows slightly out of order, so `query_chunks` re-sorts them in an outer `materialized` CTE.
- **Remaining limit:** The scan stops after `hnsw.max_scan_tuples` (20,000), so an extremely selective filter can still come up short.
- **Lesson:** Approximate indexes plus filters can fail silently. Test filtered queries specifically.

### 6. The baseline eval was too easy to show improvements (Step 2)
- **Symptom:** Paper-level MRR was already 0.980, which left no room to measure later steps.
- **Cause:** Finding the right *paper* is easy. Finding the right *passage* is the hard part, and it's what generation needs.
- **Fix:** Added page labels to the 14 detail questions and a page-level metric. Page MRR was 0.629, which leaves real room for improvement.
- **Lesson:** Make sure the metric can actually measure the thing you're trying to improve.

### 7. Re-sorting undid the per-paper cap (Step 4)
- **Symptom:** With `max_per_paper=1`, papers@5 was 1.85, *lower* than with a cap of 2.
- **Cause:** `select_diverse` re-sorted the final list by score. Backfilled same-paper chunks score high, so the sort moved them back to the top.
- **Fix:** Backfilled chunks stay at the end and the list isn't re-sorted. `test_select_diverse_puts_backfill_after_other_papers` guards this.
- **Lesson:** A diversity rule and a "sort by score" step work against each other.

### 8. The candidate pool was too small for diversity (Step 4)
- **Symptom:** The cap had little visible effect.
- **Cause:** Over-fetching 4× for k=5 meant 20 candidates, which held only about 2.4 distinct papers on average. There was almost nothing else to choose from.
- **Fix:** Raised `CANDIDATE_MULTIPLIER` to 10. The top 40 held about 5.1 papers and the top 100 about 14.6.
- **Lesson:** Look at the candidate pool before tuning the selection rule.

### 9. Diversity costs depth (Step 4 finding, not a bug)
- **Observation:** As the cap goes from none to 1, papers@5 rises from 1.15 to 4.85, but page MRR falls from 0.629 to 0.517.
- **Cause:** For detail questions, the correct passage is often the paper's 2nd or 3rd chunk. The cap swaps it for a weak chunk from another paper (about 0.40 instead of 0.75).
- **Decision:** The default is `max_per_paper=None`. Turn the cap on for broad questions. Revisit it after the relevance threshold (Step 6).

### 13. The cross-encoder over-rewards title and abstract chunks (Step 5)
- **Symptom:** Reranking with the cross-encoder alone raised paper MRR to 1.000 and page hit@5 from 0.786 to 0.929. But page hit@1 *fell* from 0.500 to 0.286, and page MRR fell from 0.629 to 0.532. In 7 of 10 misses its top pick was page 1.
- **Cause:** `ms-marco-MiniLM-L-6-v2` was trained on short web passages, where repeating the query's words usually means relevant. On papers, the title and abstract chunk repeats the question's words the most. It even ranked a title and author-list chunk first. Sometimes the abstract really does answer the question, so part of the drop comes from the single-page labels being strict.
- **Things that didn't help:** The larger L-12 model gave the same results. Changing the number of candidates (10 to 50) barely mattered.
- **Fix:** Blend the scores. Turn each set into a z-score within the query, then use `0.3 × cross + 0.7 × cosine`. Page MRR rose to 0.695 (best so far), page hit@1 to 0.571, and page hit@5 stayed at 0.929.
- **Caveat:** The 0.3 weight was tuned on only 14 page-labelled questions, so treat it as rough.
- **Lesson:** A stronger model trained on different data can bring its own bias. Read the misses, not just the averages.

### 14. Reference-list chunks rank high in dense search (Step 5 finding, fixed in Step 5b)
- **Symptom:** For the fuzzy dark matter question, dense search ranked three **bibliography** chunks (page 6) above every real passage. Across the eval set, 17% of the dense top-10 results were reference chunks, and 12 of 40 questions had one in the top 3. The cross-encoder alone was less affected (8.5%), and the 0.3 blend sat in between (14%).
- **Cause:** References are lists of paper titles on the same topic, so their embeddings sit close to topical questions. They contain no answers.
- **Fix (tag and filter):**
  - `ingest.reference_score()` / `is_reference_chunk()` score each chunk per 1000 chars on: years, author initials, numbered `[N]` entries, volume/issue/DOI patterns, and venue words. In-text citations like `(Bair et al., 2006)` are *subtracted*.
  - Chunks scoring ≥ 12 get `metadata.is_reference = true`. `ingest_pdf` tags new PDFs; `backfill_reference_flags.py` tagged the existing 3,475 chunks (13.6%).
  - `_filter_clause` excludes flagged chunks unless `include_references=True`.
- **Tuning:**
  - The first draft counted `et al.` and every year, so prose with lots of author-year citations scored like a bibliography. Subtracting in-text citations fixed that.
  - The threshold came from hand-labelling 20 random chunks per score band: about 30% references at 8–12, about 80% at 12–16, about 90% above 20.
  - None of the 70 chunks on eval answer pages scores above 12.
  - A heuristic stand-in label ("a neighbour scores ≥ 30") badly underestimated precision, because author-year bibliographies score lower throughout. Hand-labelling was necessary.
- **Result:**
  - Dense: page MRR 0.629 → 0.644, page hit@10 0.929 → 1.000.
  - Blend 0.3: page MRR 0.695 → **0.723**, page hit@5 0.929 → **1.000**.
  - Cross-encoder only: no change (0.532 → 0.523), since it already ignored references.
  - Latency: no measurable cost.
- **Known gaps:**
  - Some author-year reference tails score 8–12 and stay searchable.
  - A few flagged chunks are acknowledgments, or a conclusion that runs into "References".
  - Flagged chunks can still appear as neighbours in context expansion.
- **Lesson:** Fix junk at the source (ingest) rather than hoping a later stage, like the reranker, out-ranks it. And tune heuristics on real data samples, not on the averages alone.

### 15. Reranking is slow on CPU (Step 5)
- **Observation:** Median latency rises from about 95 ms to about 1,050 ms with 30 candidates, and to about 3.2 s with `max_per_paper` (50 candidates). The cross-encoder runs once per candidate.
- **Decision:** `rerank=False` by default in `retrieve()`. Generation will turn it on. Loading the model takes about 5 s and happens on first use (`lru_cache`), so code that doesn't rerank never pays that cost.

### 18b. A relevance gate tuned on the eval questions rejected real users' wording (Step 6)
- **Symptom:** A cross-encoder gate at score ≥ 0 looked ideal on the eval set. It rejected 95% of 21 unanswerable questions, and every answerable question's best chunk scored ≥ +1.28. But on 10 casual rewrites of answerable questions ("does your pupil get bigger when you think hard?"), it wrongly said "not found" for 4. Three of those already had the right paper ranked first.
- **Cause:**
  - The eval questions were written while reading the papers, so they reuse each paper's vocabulary and score unrealistically high.
  - The cross-encoder (trained on web search queries) scores informal wording against formal academic text low.
  - A cosine-only gate at 0.55 had the same problem, just less (2/10 wrongly rejected).
- **Fix:**
  - Added the 10 casual questions to the eval as a `casual` type. They count toward wrong rejections but not ranking metrics.
  - Made the combined gate reject a question only when **both** scores fail (cross-encoder < 0 **and** cosine < 0.55). Result: 90% of unanswerable questions rejected, 0/40 answerable lost, and 1/10 casual rejected (one whose retrieval had already found the wrong paper).
- **Design choices:**
  - The gate is **question-level** (it looks at the best candidate), not a per-chunk cut-off. One labelled answer passage scores −0.09, and a per-chunk cut would delete it.
  - Wrongly rejecting an answerable question can't be undone, while accepting an off-topic one can be caught at generation. So the gate leans lenient.
- **Lesson:** An eval set written by the person who built the system flatters it. Test with questions phrased the way real users ask. Also weigh which kind of mistake is worse before picking a threshold.

### 27. The app's results change with the "number of sources" setting (2026-12-07, fixed)
- **Symptom:** The full app config (blend 0.3, cap 2, ±1 expansion, gate) gave different results at k=10 than at k=5. This wasn't just more results, but a different top 5 and a different gate decision:

  | | Page hit@5 | Page MRR | Unanswerable rejected |
  |---|---|---|---|
  | k=5 (app default) | 0.870 | 0.750 | 90% |
  | k=10 | 0.783 | 0.717 | 86% |

  At k=10, page hit@10 is also 0.783, so the extra 5 results never added a correct page.
- **Cause:** With the cap on, `retrieve()` fetches `10 × k` candidates (50 at k=5, 100 at k=10), and two later steps depend on that pool:
  1. **Gate:** it uses the best cross-encoder score in the pool, so a bigger pool means more chances of one lucky match. "What is the time complexity of Dijkstra's algorithm?" was rejected at k=5 (best −0.15 over 50) but answered at k=10: candidate **#99** by cosine, from a path-planning paper, scored +0.64.
  2. **Blend:** the z-scores use the pool's mean and spread, so 50 extra weak candidates change every chunk's blended score and can reorder the top.
  - Also: with the cap at 2, a paper never contributes more than 2 chunks while other papers remain. If the labelled page isn't among its paper's top 2, raising k can't find it.
- **Fix:** `retrieve()` now fetches a fixed `CANDIDATE_POOL = 50` (or k, if larger) whenever it reranks or caps, instead of `10 × k`. Plain dense search still fetches just k.
  - **Results:** k=10 now gives the same top-5 metrics as k=5: page hit@5 0.783 → 0.870, page MRR 0.717 → 0.750, gate 86% → 90%. Latency dropped from 3.4 s to 1.8 s.
  - The k=5 run is identical to before (its pool was already 50), which confirms nothing else changed.
  - **Cost at k=10:** paper hit@1 0.983 → 0.967 (one topic question moved from rank 1 to 2). It also gives a little less diversity: with 2 chunks per paper, 10 results need 5 papers, and the cap had to backfill in 17/75 questions (2/75 with 100 candidates), with 6.1 vs 6.9 distinct papers among the 10 results.
  - **Cost at k=3:** reranks 50 instead of 30 (about +0.7 s).
- **Lesson:** Settings that size the candidate pool also change scores computed *over* the pool (maximum, mean, spread). Run the eval with the exact settings the app uses.

### 28. "Explain the second point" explained the first point (2026-12-07, fixed)
- **Symptom:** In the recorded RL-in-robotics test (report handoff, turn 3), "Explain the second point in more detail" was rewritten to "...for **automating walking and movement**?", which is the *first* bullet. The second bullet was "Mastering Object Manipulation". The handoff doc had recorded this turn as a success.
- **Cause:** `_conversation_text` cut every earlier answer to `REWRITE_ANSWER_CHARS = 600` before the follow-up rewrite saw it. The turn-2 answer was 1,407 chars: the first bullet started at char 502, the second at **831**, so the rewrite model only ever saw one bullet and guessed.
- **Fix:** The **latest** answer is now sent in full; older answers are still cut to 600 chars. That's fine for cost: even a Detailed answer is about 1,100 tokens.
  - Live check on the recorded conversation: the old version rewrote it to "...automating walking and movement?". The new version returned "How do robots use reinforcement learning for **mastering object manipulation**?" twice.
  - Test: `test_rewrite_sees_the_whole_latest_answer_but_cuts_older_ones`.
- **Also seen:** Gemini returned `503 UNAVAILABLE` ("high demand") during the check. It's temporary and server-side; the app's fallback search covers it.
- **Lesson:** Truncation that's safe for *topic* ("the topic is near the start") isn't safe for *structure* references like "the second point" or "the last example". Also, check that a recorded "success" actually did the right thing, not just something plausible.

---

## Tooling and environment

### 10. Broken strings in generated notebook and test code
- **Symptom:** Notebook cell 3 looked malformed, and `test_merge_overlapping` failed.
- **Cause:** Code was written through a bash heredoc into Python, so each `\n` became a real line break inside string literals.
- **Fix:** Fixed the strings by hand. Notebook cells are now generated from a script written with raw strings (`r"""..."""`).
- **Lesson:** Escape sequences change meaning every time code passes through a shell layer.

### 11. "IProgress not found" warning in Jupyter
- **Symptom:** A warning appeared on the import cell, and progress bars didn't render.
- **Cause:** `ipywidgets` wasn't installed in the project's `.venv`, which is the notebook kernel.
- **Fix:** `pip install ipywidgets` inside `.venv`.
- **Lesson:** Install packages into the environment the kernel uses, not the global Python.

### 12. Tests must not touch the real table
- **Risk:** Test fixtures call `delete_all()`.
- **Guard:** `conftest.py` sets `PAPERPRO_TABLE=chunks_test` before `store.py` is imported, so tests use a separate table.
- **Lesson:** Point tests at a separate table *before* any module that connects to the database is imported.

### 16. `UnicodeEncodeError: 'charmap' codec` when printing chunks (Windows)
- **Symptom:** Printing chunk text in a terminal script crashed on characters like `σ` or Chinese author names.
- **Cause:** The Windows console defaults to the cp1252 encoding, which can't represent those characters. Jupyter isn't affected.
- **Fix:** Run with `PYTHONIOENCODING=utf-8` (PowerShell: `$env:PYTHONIOENCODING="utf-8"`).

### 17. Hugging Face "symlinks not supported" warning (Windows)
- **Symptom:** A long `UserWarning` appeared the first time a model (the cross-encoder) was downloaded.
- **Cause:** Windows blocks symlinks unless Developer Mode is on. The Hugging Face cache falls back to copying files, which only uses a bit more disk space.
- **Fix:** Harmless. Silence it with `HF_HUB_DISABLE_SYMLINKS_WARNING=1`, or turn on Developer Mode.

### 18. Rerunning `build_library` adds almost nothing (2026-12-03)
- **Symptom:** Running the library build again to grow the corpus would fetch the same papers and skip them all as already ingested.
- **Cause:** The random offset per (category, year) cell comes from `--seed` (default 0), so the same seed and years give the same arXiv windows. A different seed can still overlap stored papers and leave cells short. Also, the summary counted skipped papers as new.
- **Fix:** Added `--target-per-cell N` top-up mode. It counts stored papers per (field, year), fetches only the shortfall, skips arXiv IDs already in the DB before downloading, and retries short groups nearer the top of the results. It runs headless through `.github/workflows/top_up_library.yml`.
- **Lesson:** The local `data/pdfs` folder (338 PDFs) is not the source of truth. Supabase held 322 papers, because some downloads were never ingested (no text, or failures). Measure the corpus with `corpus_stats` or the DB, not with the PDF folder. There are 33 categories, so 5 per cell is 165 per year and 1,485 for 2017–2025.

### 19. Top-up on GitHub Actions added only 25 of 1,163 papers (2026-12-03)
- **Symptom:** The Actions run took 2h 43m, reported success, and added 25 papers (all Astrophysics). The log showed 882 `Page request resulted in HTTP 429` errors, and the GitHub log viewer struggled to load the job.
- **Cause:** arXiv rate-limits (HTTP 429) GitHub's shared runner IPs: other jobs on the same IPs use up the quota. The `arxiv` client retries only 3 times, 3 s apart. The top-up caught each failure, moved on to the next search, and exited 0, so the job looked green. The same searches worked from a home network.
- **Fix:** `search_with_backoff` waits 60 s / 180 s / 600 s on 429/503 before giving up on a search. After 5 searches in a row fail, the run stops with exit code 1, and it also exits 1 if nothing was added. Searches now request only the results they need (`page_size`), not 100.
- **Lesson:** Don't scrape arXiv from shared cloud IPs; run bulk downloads from your own machine. A batch job that swallows errors must still fail loudly when it achieves nothing.
- **Unrelated:** `relation "supabase_migrations.schema_migrations" does not exist` in the Supabase logs comes from the dashboard looking for CLI migrations. This project doesn't use them, so it's harmless.

### 20. Database over Supabase's free 0.5 GB after growing to 1,485 papers (2026-12-04)
- **Symptom:** Supabase warned "Projects exceeding quota": 583 MB in the dashboard, against a 0.5 GB limit.
- **Cause:** Embeddings, not text. 118,829 chunks × 384 float32 = 1.5 KB each, stored in the table/TOAST *and* again in the HNSW index (232 MB of the 557 MB `chunks` table).
- **Fix:** Store embeddings as `halfvec(384)` (16-bit) with a `halfvec_cosine_ops` index (`backend/scripts/migrate_to_halfvec.py`; `store.py` and `schema.sql` updated). The database went from 569 MB to 387 MB and the index from 232 MB to 133 MB, with every paper kept. Eval: hit@1 0.90 → 0.95, MRR 0.917 → 0.968, so no loss; the small gain is probably from rebuilding the index in one go rather than inserting into it incrementally.
- **Gotcha:** The first index build failed with `could not resize shared memory segment ... No space left on device` after `set maintenance_work_mem = '256MB'`. The free instance's shared memory is small. The default 32 MB with `max_parallel_maintenance_workers = 0` worked (~5.5 min). The column conversion and index drop share a transaction, so the failure only left the table without a vector index (search still worked, just slower) until the rebuild.
- **Lesson:** Measure with `pg_total_relation_size` / `pg_relation_size` before deleting data. Deleting rows wouldn't have freed space without `VACUUM FULL` anyway.

### 21. Streamlit crash: `st.session_state['prefs']` is read-only (2026-12-06)
- **Symptom:** Right after logging in, the app crashed with `StreamlitValueAssignmentNotAllowedError: st.session_state['prefs'] is read-only`.
- **Cause:** The preferences form was created with `st.form("prefs")`. A form's key is registered in `st.session_state`, so it took the same key the app uses to hold the user's preferences (`state.prefs`).
- **Fix:** Renamed the form to `st.form("prefs_form")`.
- **Lesson:** Widget and form keys share one namespace with `st.session_state`. Give them names that can't match a state variable. Streamlit's `AppTest` caught this before a manual run did.

### 22. Gemini calls failed: 404 for `gemini-2.5-flash`, then 400 INVALID_ARGUMENT (2026-12-06)
- **Symptom:** The first live answer failed with `404 NOT_FOUND: models/gemini-2.5-flash is no longer available to new users`. After switching to `gemini-3.5-flash-lite`, it failed with `400 INVALID_ARGUMENT` and no other details.
- **Cause:** Google stops offering older models to new API keys, even though `models.list()` still lists them. The 400 came from `ThinkingConfig(thinking_budget=0)`, the Gemini 2.5 way to turn thinking off. Gemini 3.x expects `thinking_level` instead.
- **Fix:** The default model is now `gemini-3.5-flash-lite` (overridable with `GEMINI_MODEL` in `.env`), and thinking is set with `ThinkingConfig(thinking_level="minimal")`.
- **Lesson:** Keep the model name in config, not code. When an API returns a bare 400, strip the request down to the minimum and add options back one at a time.
- **Also:** `.env` had the key under a typo (`GMEINI_API_KEY`), so the app would have reported the key as missing.

### 23. `AttributeError: module 'backend.rag.generate' has no attribute 'AUDIENCES'` in the running app (2026-12-06)
- **Symptom:** After the answer-style preferences were added, the already running Streamlit app crashed in `answer_style_panel`. The file on disk did define `AUDIENCES`, and all tests passed.
- **Cause:** The server still had the old `generate` module in memory. Streamlit only reloads changed modules inside the script's folder (`frontend/`), and `load_backend()` is wrapped in `@st.cache_resource`, which kept returning the old module object.
- **Fix:** Restart the server (`Ctrl+C`, then `streamlit run frontend/app.py`).
- **Lesson:** After editing anything in `backend/`, restart Streamlit. Edits to `frontend/app.py` alone are picked up on rerun.

### 24. "Answer length" setting barely changed the answers (2026-12-06)
- **Symptom:** Detailed answers were hardly longer than Standard ones. Measured on two questions: Detailed came out at 238-382 words against a 400-600 target, and once at 328 words vs 300 for Standard.
- **Cause:** The length was a bare word count ("aim for about 400-600 words") at the end of the system prompt, about 1,800 words of sources before the question. Flash-Lite models lean short, the "answer ONLY from the sources" rule makes them cautious, and the model pays most attention to the instruction closest to the question. In an existing chat it also tends to copy the length of earlier answers.
- **Fix:** (1) Each length now prescribes a structure, not just a count. Brief is 2-4 sentences with no lists. Detailed has a heading per aspect, covers every relevant source's method, findings and limitations, and compares the sources. (2) A one-line length reminder is appended right after the question. Result: Direct answers went to 61-65 / 200-212 / 701-791 words for Brief / Standard / Detailed, and Feynman to 115 / 290 / 1,050-1,070.
- **Lesson:** Describe the form an answer should take, not only its size, and put the instruction that matters most next to the question.

### 25. Follow-up questions failed or drifted off-topic (2026-12-06)
- **Symptom:** In a chat about RL in robotics, "Explain the second point in more detail" returned "not covered", and "What are the limitations?" was answered from unrelated papers (vehicle routing, threat modeling). Each follow-up also got a new set of sources, so [2] in one answer wasn't [2] in the next.
- **Cause:** Retrieval only saw the follow-up text. "The second point" matches nothing, and "limitations" alone matches any paper's limitations section. The earlier fallback (retry with the previous question added) only ran when the first search found nothing, so a vague follow-up that matched the wrong papers was never retried.
- **Fix:** (1) With chat history, a Gemini call (few-shot prompt, JSON output) rewrites the message into a standalone question and flags whether it's a follow-up. (2) For follow-ups, the previous answer's sources are reloaded by chunk id (now saved in each citation) and kept first with the same [n] numbers, with 3 slots left for new results. (3) If the rewrite call fails, it falls back to searching the previous question plus the follow-up. All four turns now answer on-topic, and a new topic in the same chat is detected and starts fresh.
- **Gotcha:** At first, carried sources piled up (5 → 8 → 10) until a new aspect like limitations got no new papers. Fixed by capping carried sources at `MAX_SOURCES - NEW_SOURCE_SLOTS`.
- **Lesson:** Retrieval needs a standalone query. Resolve references against the conversation before searching, not after.

### 26. Carried-over sources showed a cosine of 5.3 (2026-12-06)
- **Symptom:** In the report test runs, sources kept from the previous answer had no cross-encoder score and "cosine" values like 5.278, which is impossible for a cosine similarity.
- **Cause:** Each saved citation stored one `score`: the cross-encoder score when reranking was on, otherwise the cosine. `previous_sources` restored that single value as the cosine. Only the displayed scores were wrong; which sources were used, their order and the answers were unaffected.
- **Fix:** Citations now save `cosine` and `rerank_score` separately, and `previous_sources` restores both. `score` is kept only as a fallback for answers saved earlier. A test checks that both survive the round trip.
- **Also from the same runs:** one follow-up rewrite failed silently (most likely a free-tier rate limit during a burst of ~25 calls), and the fallback handled it. The error message is now kept (`PreparedAnswer.rewrite_error`) and shown in the prompt inspector.
- **Lesson:** Don't store a field whose meaning depends on a setting. Save each quantity under its own name.

### 27. User uploads: duplicate PDFs were owned by the first uploader, and filters hid untagged uploads (2026-12-07)
- **Symptom (found while adding paper uploads, before release):** (1) If two users uploaded the same PDF, or a user uploaded a paper already in the library, the second upload printed "already in database" and did nothing. That user could never search it, because the stored chunks belonged to the other owner. (2) An upload with no field or year vanished from search as soon as the user picked a field or narrowed the year slider.
- **Cause:** (1) `paper_id` was a hash of the file bytes alone, and the duplicate check and the chunk IDs (`on conflict do nothing`) were shared across all owners. (2) `_filter_clause` required `metadata->>'field' = any(...)`, which is false (NULL) when the key is missing.
- **Fix:** (1) Uploads hash `owner_id + bytes`; library papers still hash the bytes alone, so existing IDs didn't change. Adding by arXiv ID first checks whether the shared library already has the paper and says so instead of storing a copy. (2) The field and year conditions let `source = 'upload'` chunks through when the key is missing. Tagged uploads are filtered like any other paper.
- **Also:** the arXiv ID regex first rejected `arxiv.org/pdf/2412.01208v2.pdf`, because its lookahead refused a following `.`. It now only refuses `.<digit>`.
- **Lesson:** A content hash identifies the file, not who it belongs to. In a multi-user store, put the owner in the key.

---

<!-- Template for new entries:
### N. Short title (Step X / date)
- **Symptom:**
- **Cause:**
- **Fix:**
- **Lesson:**
-->

# Turns a question into the most relevant chunks from the paper library
#
# How it works:
#   1. Embed the question with the SAME model used for the chunks (store.embed_texts),
#      so question and chunks are points in the same 384-dimensional space.
#   2. Ask Postgres for the chunks whose vectors are closest (cosine distance, HNSW index).
#      Optional metadata filters (field, year, paper) are applied in SQL.
#   3. Optionally rerank: re-score the candidates with a cross-encoder (see rerank.py).
#      Relevance gate: if even the best candidate scores below a threshold, return nothing, so the
#      caller can say "not found" instead of answering from unrelated chunks.
#   4. Optionally diversify: over-fetch candidates, then cap how many chunks one paper may take.
#   5. Optionally expand context: attach the neighbouring chunks so text isn't cut mid-thought.
#   6. Return RetrievedChunk objects so later stages (LLM, API, UI) can cite their sources.
from collections import Counter
from dataclasses import dataclass, field

from backend.rag.rerank import RERANK_WEIGHT, rerank as rerank_chunks
from backend.rag.store import embed_texts, get_chunks_by_ids, query_chunks

# When reranking or diversifying, fetch this many dense-search candidates, whatever k is (or k itself
# if k is larger). The cross-encoder scores all of them (~35 ms each on CPU) and the cap chooses from them.
# Fixed rather than a multiple of k (it used to be 10 x k) because two steps compute over the whole pool:
# the relevance gate takes the BEST cross-encoder score in it, and the blend standardises scores by its
# mean and spread. With a pool that grew with k, the "sources per answer" setting changed which questions
# were rejected and how the top results were ordered (docs/issues_log.md #27).
# Why 50: papers contribute many similar chunks, so small pools hold few papers (top 20: ~2.4, top 40:
# ~5.1). A 50-pool holds ~11 papers on average, enough for the cap at the app's default k=5. At k=10 the
# cap backfills more often than it did with 100 candidates (17 vs 2 of 75 questions; 6.1 vs 6.9 papers)
CANDIDATE_POOL = 50

# Relevance gates (Step 6). Applied to the BEST candidate only: if it falls short, the question is
# treated as not covered by the library and retrieve() returns []. They are not per-chunk cut-offs:
# an answer passage can itself score low (one labelled answer has a cross-encoder score of -0.09)
# while the best chunk for the same question scores high.
#
# Recommended: use BOTH, so a question is rejected only when both models say it's irrelevant
# (retrieve(..., rerank=True, min_rerank_score=MIN_RERANK_SCORE, min_cosine=MIN_COSINE)).
# On the eval set that rejected 90% of unanswerable questions and no answerable ones.
#
# Cross-encoder scores are logits of a relevant/not-relevant classifier: sigmoid(score) is its
# probability of relevance, so 0 means "50/50". Alone it was the sharpest on the eval questions
# (95% rejected, best answerable chunk >= +1.28), but it wrongly rejected 4/10 questions phrased
# casually ("does your pupil get bigger when you think hard?") because casual wording scores low
# against academic text, even when the right paper ranks first.
MIN_RERANK_SCORE = 0.0
# Cosine similarity has no such meaning (0.5 is not "50% relevant"), so this value is empirical.
# Paired with the cross-encoder it rescues casual questions (e.g. "why does ice float": cos 0.54,
# cross-encoder +1.02). Without reranking, use about 0.5 instead: 0.55 alone rejected 2/10 casual questions
MIN_COSINE = 0.55


@dataclass
class RetrievedChunk:
    chunk_id: str          # "{paper_id}_{chunk_index}"
    paper_id: str          # 12-char content hash of the PDF
    title: str
    page: int
    content: str           # the chunk that matched the question
    score: float           # cosine similarity: 1.0 = same meaning, ~0 = unrelated
    metadata: dict = field(default_factory=dict)  # arxiv_id, field, category, year, ...
    context: str = ""      # content plus neighbouring chunks when expanded; equals content otherwise
    rerank_score: float | None = None  # cross-encoder relevance (higher = better) when reranked

    # Human-readable source, e.g. "Attention Is All You Need (arXiv:1706.03762), p. 3"
    def citation(self):
        arxiv_id = self.metadata.get("arxiv_id")
        source = f" (arXiv:{arxiv_id})" if arxiv_id else ""
        return f"{self.title}{source}, p. {self.page}"


# "96b433e430eb_14" -> 14 (the chunk's position within its paper)
def chunk_index(chunk_id):
    return int(chunk_id.rsplit("_", 1)[1])


# Convert a row dict from the store into a RetrievedChunk
def _to_retrieved_chunk(row):
    metadata = dict(row["metadata"])
    return RetrievedChunk(
        chunk_id=row["id"],
        paper_id=metadata.pop("paper_id"),
        title=metadata.pop("title"),
        page=metadata.pop("page"),
        content=row["content"],
        # Embeddings are normalized, so cosine similarity = 1 - cosine distance
        score=1 - row["distance"],
        metadata=metadata,
        context=row["content"],
    )


# --- Diversity -------------------------------------------------------------------------------

# True if chunk sits within `distance` positions of an already-selected chunk from the same paper
def _is_near_selected(chunk, selected, distance):
    position = chunk_index(chunk.chunk_id)
    return any(
        other.paper_id == chunk.paper_id and abs(chunk_index(other.chunk_id) - position) <= distance
        for other in selected
    )


# Choose k chunks from best-first candidates, so one paper can't take every slot.
#   max_per_paper  at most this many chunks per paper (None = no cap)
#   skip_within    skip chunks this close to an already-selected chunk of the same paper. With context
#                  expansion of w neighbours, a chunk within w of a selected one is already in its window
# If the cap leaves fewer than k (e.g. the search was filtered to one paper), the best skipped
# chunks are added back at the END ("backfill"), so callers still get k results when k exist.
# The result is deliberately NOT re-sorted by score: backfilled chunks usually score higher than
# other papers' chunks, so sorting would push them back to the top and undo the diversity.
def select_diverse(candidates, k, max_per_paper=None, skip_within=0):
    selected, capped = [], []
    chunks_per_paper = Counter()

    for chunk in candidates:
        if len(selected) == k:
            break
        if skip_within and _is_near_selected(chunk, selected, skip_within):
            continue  # its text will already be included; never worth a slot
        if max_per_paper is not None and chunks_per_paper[chunk.paper_id] >= max_per_paper:
            capped.append(chunk)  # good chunk, but its paper is full; keep it for backfill
            continue
        selected.append(chunk)
        chunks_per_paper[chunk.paper_id] += 1

    # Backfill with the best capped chunks if there weren't enough other papers
    for chunk in capped:
        if len(selected) == k:
            break
        if not (skip_within and _is_near_selected(chunk, selected, skip_within)):
            selected.append(chunk)

    return selected


# --- Context expansion -----------------------------------------------------------------------

# Join two consecutive chunks, removing the text they share. The splitter repeats up to
# CHUNK_OVERLAP (150) chars from the end of one chunk at the start of the next, so we look for the
# longest end-of-left that equals start-of-right. min_overlap avoids gluing on a coincidental
# 1-2 character match; with no real overlap the texts are joined with a newline.
def merge_overlapping(left, right, max_overlap=300, min_overlap=20):
    if right in left:
        return left
    if left in right:
        return right
    for size in range(min(len(left), len(right), max_overlap), min_overlap - 1, -1):
        if left.endswith(right[:size]):
            return left + right[size:]
    return left + "\n" + right


# Fill each chunk's .context with chunks i-window .. i+window from the same paper (one DB query)
def _expand_context(chunks, window):
    def window_ids(chunk):
        position = chunk_index(chunk.chunk_id)
        return [f"{chunk.paper_id}_{i}" for i in range(max(position - window, 0), position + window + 1)]

    neighbours = get_chunks_by_ids({chunk_id for chunk in chunks for chunk_id in window_ids(chunk)})

    for chunk in chunks:
        context = ""
        for chunk_id in window_ids(chunk):
            if chunk_id == chunk.chunk_id:
                piece = chunk.content
            elif chunk_id in neighbours:
                piece = neighbours[chunk_id]["content"]
            else:
                continue  # before the first or past the last chunk of the paper
            context = merge_overlapping(context, piece) if context else piece
        chunk.context = context


# --- Main entry point ------------------------------------------------------------------------

# Return the k chunks most relevant to the question, best first.
# Optional filters narrow the search before ranking:
#   fields      e.g. ["Economics", "Statistics"]  (the field names in build_library.CATEGORIES)
#   year_range  inclusive (start, end), either side may be None, e.g. (2022, None)
#   paper_ids   restrict to specific papers, e.g. to ask about one uploaded PDF
#   include_references  also search bibliography chunks (excluded by default; see ingest.is_reference_chunk)
# Post-processing:
#   max_per_paper     at most this many chunks per paper (None = no cap)
#   expand_neighbors  attach this many neighbouring chunks on each side as .context (0 = off)
#   rerank            re-order candidates with the cross-encoder before choosing the top k
#   candidate_pool    dense-search candidates to rerank / choose from (at least k)
#   rerank_weight     share of the new order from the cross-encoder (1.0 = cross-encoder only)
# Relevance gates (None = off). If the best candidate scores below the threshold, return []:
#   min_cosine        best cosine similarity, e.g. MIN_COSINE
#   min_rerank_score  best cross-encoder score, e.g. MIN_RERANK_SCORE (needs rerank=True)
#   With both set, the question is kept if EITHER threshold is met (rejected only when both fail)
def retrieve(question, k=5, *, fields=None, year_range=None, paper_ids=None, owner_ids=("public",),
             max_per_paper=None, expand_neighbors=0, rerank=False, candidate_pool=CANDIDATE_POOL,
             rerank_weight=RERANK_WEIGHT, include_references=False, min_cosine=None, min_rerank_score=None):
    if min_rerank_score is not None and not rerank:
        raise ValueError("min_rerank_score needs rerank=True (there are no cross-encoder scores otherwise)")

    # Over-fetch when some candidates will be skipped (diversity) or re-ordered (rerank).
    # Plain dense search just takes the top k: a bigger pool would return exactly the same k
    diversify = max_per_paper is not None or expand_neighbors > 0
    fetch_k = max(k, candidate_pool) if (diversify or rerank) else k

    question_vector = embed_texts([question])[0]
    rows = query_chunks(
        question_vector, n_results=fetch_k, owner_ids=owner_ids,
        fields=fields, year_range=year_range, paper_ids=paper_ids, include_references=include_references,
    )
    results = [_to_retrieved_chunk(row) for row in rows]

    if not results:
        return []

    # Relevance gate on the best candidate. Rows arrive sorted by distance, so results[0] has the best cosine
    passes_cosine = min_cosine is not None and results[0].score >= min_cosine
    if min_cosine is not None and min_rerank_score is None and not passes_cosine:
        return []  # cosine-only gate: decide now and skip the rest

    # Rerank FIRST, so the per-paper cap and the final top k use the better ordering
    if rerank:
        results = rerank_chunks(question, results, weight=rerank_weight)
    if min_rerank_score is not None:
        # max(), not results[0]: with a blended order the top chunk isn't always the cross-encoder's favourite
        passes_rerank = max(c.rerank_score for c in results) >= min_rerank_score
        # With both gates set, keep the question if EITHER model is confident: wrongly rejecting an
        # answerable question can't be undone, while a weak match can still be caught at generation
        if not (passes_rerank or passes_cosine):
            return []
    if diversify:
        results = select_diverse(results, k, max_per_paper, skip_within=expand_neighbors)
    else:
        results = results[:k]
    if expand_neighbors > 0:
        _expand_context(results, expand_neighbors)
    return results

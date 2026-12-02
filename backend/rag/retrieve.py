# Turns a question into the most relevant chunks from the paper library
#
# How it works:
#   1. Embed the question with the SAME model used for the chunks (store.embed_texts),
#      so question and chunks are points in the same 384-dimensional space.
#   2. Ask Postgres for the chunks whose vectors are closest (cosine distance, HNSW index).
#      Optional metadata filters (field, year, paper) are applied in SQL.
#   3. Optionally diversify: over-fetch candidates, then cap how many chunks one paper may take.
#   4. Optionally expand context: attach the neighbouring chunks so text isn't cut mid-thought.
#   5. Return RetrievedChunk objects so later stages (LLM, API, UI) can cite their sources.
from collections import Counter
from dataclasses import dataclass, field

from backend.rag.store import embed_texts, get_chunks_by_ids, query_chunks

# When diversifying, fetch this many times k candidates so there are enough left after the cap.
# Papers contribute many similar chunks: on the eval set the top 20 candidates held only ~2.4
# distinct papers and the top 40 ~5.1, while the top 100 held ~14.6. 4x was too few for a cap to work
CANDIDATE_MULTIPLIER = 10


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
# Post-processing:
#   max_per_paper     at most this many chunks per paper (None = no cap)
#   expand_neighbors  attach this many neighbouring chunks on each side as .context (0 = off)
def retrieve(question, k=5, *, fields=None, year_range=None, paper_ids=None, owner_ids=("public",),
             max_per_paper=None, expand_neighbors=0):
    # Over-fetch only when we'll be skipping some candidates
    diversify = max_per_paper is not None or expand_neighbors > 0
    fetch_k = k * CANDIDATE_MULTIPLIER if diversify else k

    question_vector = embed_texts([question])[0]
    rows = query_chunks(
        question_vector, n_results=fetch_k, owner_ids=owner_ids,
        fields=fields, year_range=year_range, paper_ids=paper_ids,
    )
    results = [_to_retrieved_chunk(row) for row in rows]

    if diversify:
        results = select_diverse(results, k, max_per_paper, skip_within=expand_neighbors)
    if expand_neighbors > 0:
        _expand_context(results, expand_neighbors)
    return results

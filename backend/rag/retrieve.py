# Turns a question into the most relevant chunks from the paper library
#
# How it works (dense retrieval):
#   1. Embed the question with the SAME model used for the chunks (store.embed_texts),
#      so question and chunks are points in the same 384-dimensional space.
#   2. Ask Postgres for the chunks whose vectors are closest (cosine distance, HNSW index).
#   3. Wrap each row in a RetrievedChunk so later stages (LLM, API, UI) can cite it.
from dataclasses import dataclass, field

from backend.rag.store import embed_texts, query_chunks


@dataclass
class RetrievedChunk:
    chunk_id: str          # "{paper_id}_{chunk_index}"
    paper_id: str          # 12-char content hash of the PDF
    title: str
    page: int
    content: str
    score: float           # cosine similarity: 1.0 = same meaning, ~0 = unrelated
    metadata: dict = field(default_factory=dict)  # arxiv_id, field, category, year, ...

    # Human-readable source, e.g. "Attention Is All You Need (arXiv:1706.03762), p. 3"
    def citation(self):
        arxiv_id = self.metadata.get("arxiv_id")
        source = f" (arXiv:{arxiv_id})" if arxiv_id else ""
        return f"{self.title}{source}, p. {self.page}"


# Convert a row dict from store.query_chunks into a RetrievedChunk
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
    )


# Return the k chunks most similar to the question, best first.
# Optional filters narrow the search before ranking:
#   fields      e.g. ["Economics", "Statistics"]  (the field names in build_library.CATEGORIES)
#   year_range  inclusive (start, end), either side may be None, e.g. (2022, None)
#   paper_ids   restrict to specific papers, e.g. to ask about one uploaded PDF
def retrieve(question, k=5, *, fields=None, year_range=None, paper_ids=None, owner_ids=("public",)):
    question_vector = embed_texts([question])[0]
    rows = query_chunks(
        question_vector, n_results=k, owner_ids=owner_ids,
        fields=fields, year_range=year_range, paper_ids=paper_ids,
    )
    return [_to_retrieved_chunk(row) for row in rows]

import pytest

from backend.rag.retrieve import RetrievedChunk, retrieve
from backend.rag.store import add_chunks, delete_all, embed_texts

# Three tiny "papers" on clearly different topics
TEXTS = {
    "cats": "Cats are small domesticated felines that purr, hunt mice and sleep most of the day.",
    "stars": "Stars form when clouds of hydrogen gas collapse under gravity and ignite nuclear fusion.",
    "bonds": "Bond prices fall when interest rates rise, because existing coupons become less attractive.",
}


@pytest.fixture(autouse=True)
def library():
    delete_all()
    ids = [f"{topic}_0" for topic in TEXTS]
    metadata = [
        {"paper_id": topic, "title": f"On {topic}", "page": 1, "source": "library", "arxiv_id": f"0000.{i}"}
        for i, topic in enumerate(TEXTS)
    ]
    add_chunks(ids, list(TEXTS.values()), metadata, embed_texts(list(TEXTS.values())))
    yield


def test_returns_most_relevant_chunk_first():
    results = retrieve("How do stars ignite?", k=3)

    assert [r.paper_id for r in results][0] == "stars"
    assert all(isinstance(r, RetrievedChunk) for r in results)


def test_scores_are_similarities_sorted_best_first():
    results = retrieve("Why do bond prices drop when rates go up?", k=3)
    scores = [r.score for r in results]

    assert scores == sorted(scores, reverse=True)
    assert -1 <= scores[-1] <= scores[0] <= 1


def test_respects_k_and_owner_filter():
    assert len(retrieve("cats", k=2)) == 2
    assert retrieve("cats", k=3, owner_ids=("someone_else",)) == []


def test_citation_and_metadata():
    top = retrieve("purring felines", k=1)[0]

    assert top.citation() == "On cats (arXiv:0000.0), p. 1"
    assert top.metadata["arxiv_id"] == "0000.0"
    assert "paper_id" not in top.metadata  # promoted to its own field
